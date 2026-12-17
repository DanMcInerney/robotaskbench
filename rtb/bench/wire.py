"""What a run and its machines say to each other: lines of JSON on the
run's Unix socket, carried as the keeper's are (rtb/keeper/wire.py's `Line`), and a trial's folder as a tar.

A machine reaches the run's socket where it is (this machine) or through SSH's forward of it to a socket of its own
(rtb/bench/hosts.py). Each connection opens with one line that says what it is for:

**`{"op": "join", "machine": NAME, "tree": FINGERPRINT}`:** the machine's line to the run, held while it takes
trials. The run answers `{"plan": {...}}`, or `{"refused": why}` and closes (a tree whose code is not the run's, a
name already joined, a run that has ended). The plan is what every trial of the run shares: the run's `id`, its
`solver` (a solver's fields, rtb/box/solver.py, or None where the house plays every side) and the value of each of its
`secrets`, which the machine keeps in its process alone; `camera` (the file's conditions: None, each case's own;
False, none drawn); the `robots` its trials play, and the solver `images`, each by its ID on the run's machine. The
machine says then `{"say": "fit"}`, its images made for those robots, or `{"say": "unfit", "why": ...}` and closes.
From then on it says, each answered in turn, and every line renews every lease it holds:
- `{"say": "waiting", "running": [ids]}`: the trials it plays, each until its give has ended (a trial leased to it
  that is not among them, its record never given, is a void try: rtb/bench/queue.py's `unplayed`). Answered
  `{"waiting": [{"kind": KEY, "count": n, "trial": {...}}, ...], "yours": [ids], "drain": bool, "stop": bool, "over":
  bool}`: each kind of trial that waits and this machine may take now, how many, and one of them as `Planned.said`
  gives it; the trials still leased to it (one it runs that is not among them was taken back: its lease ran out);
  whether the run leases nothing more (`drain`), stops its trials now (`stop`), or has every trial's record (`over`).
- `{"say": "lease", "want": {KEY: n}, "never": {KEY: why}, "warm": [KEY, ...]}`: answered `{"leased": [{...trial...,
  "try": n}]}`, at most `n` of each kind, respecting the run's global adaptive concurrency limiter and preferring warm
  kinds first. `never` is each kind this machine could never hold, and why: a kind no joined machine could ever hold is
  skipped, with why.
- `{"say": "signal", "signals": [{...}]}`: live mid-trial upstream telemetry (HTTP 429, 529/503, quota exhaustion,
  healthy turns) pushed immediately by a machine so the run's global `AdaptiveLimiter` reacts before trials finish.
  Answered `{"heard": true, "drain": bool, "wait_s": float}`.
- `{"say": "alive"}`: answered `{"heard": true}` and `stop` when stopping. Renews leases during a slow keeper
  check. In stop-on-void mode, workers also use this lightweight heartbeat between capacity checks.
  A worker may include `world_void` (trial, try, failure) on its control line before it sends the trial folder.
  Only the current lease can trigger the stop. Solver signals never carry this authority.
- `{"say": "bye"}`: answered `{"bye": true}`, and the line closes. A line that closes before it is a machine lost.

**`{"op": "give", "machine": NAME, "run": ID, "id": TRIAL, "try": n, "record": {...}, "folder": bool}`:** a trial
the machine ended, on a connection of its own, so a large folder holds up no other line. With `folder`, the trial's
folder follows as a tar (`send_folder`). The run answers `{"kept": true}`, or `{"kept": false, "why": ...}` for a
trial no longer leased to the machine (its lease ran out first), whose record is not the run's.

A line that cannot be read, or that says what is not here, is answered `{"refused": why}`, and the connection closes.
"""

from __future__ import annotations

import io
import os
import struct
import tarfile
import tempfile
from pathlib import Path

from ..keeper.wire import Closed, Line, bind, connect

__all__ = ["Closed", "Line", "bind", "connect", "receive_folder", "send_folder", "socket_folder"]

RENEW_S = 5.0  # a machine's lines come at least this often: each renews its leases
FRAME = 1 << 20  # bytes: a tar is sent in frames of at most this, each after its length
HEADER = struct.Struct(">I")
FOLDER_S = 300.0  # for the next frame of a trial's folder: a machine that sends none for this long is gone


def socket_folder() -> Path:
    """A folder of the run's own for its socket, short enough for any socket's address (108 bytes on Linux, with
    SSH's forward of it at the other end), readable by this user alone."""
    return Path(tempfile.mkdtemp(prefix="rtb-run-"))


class _Frames(io.RawIOBase):
    """A tar's bytes, written to `line` in frames (the module's text)."""

    def __init__(self, line: Line):
        self.line, self.sent = line, 0

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        data = bytes(data)
        for at in range(0, len(data), FRAME):
            part = data[at:at + FRAME]
            self.line.sock.sendall(HEADER.pack(len(part)) + part)
        self.sent += len(data)
        return len(data)


def send_folder(line: Line, folder: Path) -> tuple[int, list[str]]:
    """`folder`'s files, sent on `line` as a tar in frames and a frame of none at the end: (the bytes sent, the files
    this user could not read, which are left out)."""
    frames, unread = _Frames(line), []
    line.sock.settimeout(FOLDER_S)
    with tarfile.open(fileobj=frames, mode="w|", bufsize=FRAME) as tar:
        for root, dirs, files in os.walk(folder):
            for name in sorted(dirs) + sorted(files):
                path = Path(root, name)
                try:
                    tar.add(path, arcname=str(path.relative_to(folder)), recursive=False)
                except OSError:
                    unread.append(str(path.relative_to(folder)))
    line.sock.sendall(HEADER.pack(0))
    return frames.sent, unread


class _Unframes(io.RawIOBase):
    """A tar's bytes as `send_folder` sent them, read from `line`: what its first line's read took in first."""

    def __init__(self, line: Line):
        self.line, self.left, self.ended, self.came = line, 0, False, 0

    def readable(self) -> bool:
        return True

    def _take(self, n: int) -> bytes:
        while len(self.line._buffer) < n:
            chunk = self.line.sock.recv(max(FRAME, n))
            if not chunk:
                raise Closed("the machine closed the connection in a trial's folder")
            self.line._buffer += chunk
        out, self.line._buffer = self.line._buffer[:n], self.line._buffer[n:]
        return out

    def readinto(self, into) -> int:
        while not self.ended and self.left == 0:
            (self.left,) = HEADER.unpack(self._take(HEADER.size))
            self.ended = self.left == 0
        if self.ended:
            return 0
        if not self.line._buffer:
            chunk = self.line.sock.recv(min(self.left, FRAME))
            if not chunk:
                raise Closed("the machine closed the connection in a trial's folder")
            self.line._buffer = chunk
        n = min(len(into), self.left, len(self.line._buffer))
        into[:n] = self.line._buffer[:n]
        self.line._buffer = self.line._buffer[n:]
        self.left -= n
        self.came += n
        return n


def receive_folder(line: Line, into: Path) -> tuple[int, list[str]]:
    """A trial's folder as `send_folder` sent it, unpacked into `into` (made here) by tarfile's `data` rule, so nothing
    lands outside it: (the bytes that came, the entries refused by that rule)."""
    into.mkdir(parents=True, exist_ok=True)
    line.sock.settimeout(FOLDER_S)
    frames, refused = _Unframes(line), []
    with tarfile.open(fileobj=io.BufferedReader(frames, FRAME), mode="r|") as tar:
        for member in tar:
            try:
                tar.extract(member, into, filter="data")
            except (tarfile.FilterError, OSError) as e:
                refused.append(f"{member.name}: {e}")
    while not frames.ended:  # what a tar's end leaves of its last frame
        frames.readinto(bytearray(FRAME))
    return frames.came, refused
