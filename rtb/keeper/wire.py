"""What a keeper and whoever asks it say to each other: lines of JSON on a Unix socket in the keeper's folder.

Every connection opens with one line that says what it is for:

- `{"op": "status"}`: one answer, the keeper's `status`, and the connection is over.
- `{"op": "frames", "device": device, "share": number}`: one-way report from the shared renderer of
  recent demand, the larger of combined drawing and the slowest camera's latency as a share of its period.
- `{"op": "holds", ...a trial, as below..., "beside": [...trials...], "most": n}`: one answer, `{"holds": {"count",
  "trials", "why", "never"}}`: how many trials like it the machine would take now beside the ones it holds and
  those its asker says are coming, from how many measured trials of its kind that is known, why not one more, and
  why it could never hold one (None where it could).
- `{"op": "disk", "id": trial, "names": [...]}`: one answer, `{"disk": {...}}`: a look at what those of the trial's
  containers wrote of their own and at what is free on Docker's disk (disk.py).
- `{"op": "trial", "id": ..., "kind": ..., "use": {...} | null, "boxes": [{...}, ...], "devices": [...],
  "cores": n, "limits": {"most": n | null, "leave": share}, "owner": word, "resume": bool, "booting": bool}`: **a
  trial's line**, held by the trial's owner for the trial's whole life. `devices` are those that may draw its cameras
  (none: it draws nothing), `cores` the CPUs its robots' computers have, `limits` what its owner set of the machine
  (room.py's `Limits`), and `owner` its owner's own word for it, told back in `status`. With `resume`, the line of a
  trial that runs already, taken up again (its keeper died, or its owner gave up on an answer): it has its room at
  once, as booting where `booting` says so, else as up; with a keeper just started, once it has looked at the
  machine.
  The keeper answers `{"waits": why}` as often as the reason changes, then `{"room": {...}}`: the trial has room,
  and its answer says where its parts run (`worlds`, `rest`, `interrupts`: CPUs), which device draws its cameras
  (`device`) and where the keeper writes what it measures of it (`folder`). Then the owner says, each answered in
  turn:
  - `{"say": "boot"}`: answered `{"boot": true}` when its boot may start (again, for a boot tried again);
  - `{"say": "up", "slot": optional standing slot id}`: it is up: its robots have booted and its world has built all it builds, and from here its
    world runs on the worlds' cores;
  - `{"say": "ended", "what": "counted" | "machine" | "camera_late" | "camera_failed" | "other"}`: it is over, judged so;
  - `{"say": "remove", "only": [names]}`: those of its things, removed, and the trial goes on (a boot that failed);
  - `{"say": "remove"}`: answered `{"removed": [...], "left": [...]}` once the keeper has removed everything that
    carries the trial's label, and the room is free. Its folder of measurements stays until the line closes.
  `up` said of a trial that is up, and `ended` of one ended so, are answered as done, and move nothing again: a
  line taken up again says again what its answer had not come back for.
  **The line is the owner's life.** One that closes before `remove` was answered, while it is the trial's line (no
  later one has taken the trial up again), is an owner that died or was stopped: the keeper removes the trial's
  things itself, as the sweep of a dead run's leftovers. A move that fails in the keeper is answered `{"refused":
  why}`, and the trial stays: nothing but a closed line is its owner's end. So `Line` says `Closed` for every way a
  line breaks, and nothing else does.

**Whose a thing is** is said by its labels (`LABELS`), which everything a trial makes in Docker carries: the keeper's
own name, the trial's id, the part it plays (`PARTS`), and for a container whose CPU is to be sampled the file its
samples go to, in the trial's folder.

A line is one JSON object and a newline, UTF-8, each way. A keeper that cannot read a line, or is asked what it does
not know, answers `{"refused": why}` and closes.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

SOCKET = "keeper.sock"  # in the keeper's folder
TRIALS = "trials"  # in the keeper's folder: a folder for each trial, by its id, of what the keeper measures of it
KEEPER, TRIAL, PART, SAMPLE = ("robotaskbench.keeper", "robotaskbench.trial", "robotaskbench.part",
                               "robotaskbench.sample")  # the labels on everything a trial makes
SLOT = "robotaskbench.slot"  # standing containers are sampled under the current trial, never removed with it
LABELS = (KEEPER, TRIAL, PART, SAMPLE)
WORLD, ROBOT, BOX, OTHER = "world", "robot", "box", "other"  # a container's part
PARTS = (WORLD, ROBOT, BOX, OTHER)
LINE_MOST = 1 << 20  # bytes: nothing said here is near it
SEND_S = 30.0  # for a line to take what is sent: each is a few hundred bytes, and the other end is on this machine


class Closed(ConnectionError):
    """The other end closed the connection, or the line broke (reset, or not read in `SEND_S`): gone, as this end
    sees it."""


class Line:
    """One connection, either end: `send` a JSON object, `receive` the next."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._buffer = b""

    def send(self, message: dict) -> None:
        """`Closed` where the line is broken: what else fails here is the sender's own (serve.py's `_trial`)."""
        self.sock.settimeout(SEND_S)  # whatever a look at the line left it at (serve.py's `owner_gone`)
        try:
            self.sock.sendall(json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n")
        except OSError as why:
            raise Closed(f"the line broke: {why}") from why

    def receive(self, timeout_s: float | None = None) -> dict:
        """The next message; `Closed` where the other end has gone or the line broke, `TimeoutError` where none came
        in `timeout_s`."""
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
        """Whether the other end has closed the line, by a look that takes nothing off it: for a line on which
        nothing is waited for now."""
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
    """A socket file's address for `bind` and `connect`, for the block: the path itself, or where it is longer than
    an address holds (a folder deep in a home, a test's), the same file by way of its folder held open (Linux's
    /proc/self/fd)."""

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
    """A socket listening at `path`, whatever was left there by a keeper before."""
    path = Path(path)
    path.unlink(missing_ok=True)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    with _address(path) as address:
        sock.bind(address)
    sock.listen(128)
    return sock


def dial(path: Path, timeout_s: float = 5.0) -> socket.socket:
    """A socket connected to the one listening at `path` (a keeper's, a renderer's: rtb/render/wire.py). `OSError`
    where none listens there."""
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
    """A connection to the keeper whose socket is at `path`. `OSError` where no keeper listens there."""
    return Line(dial(path, timeout_s))
