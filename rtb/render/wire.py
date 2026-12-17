"""What a world and its renderer say to each other: a JSON line each way, and after a line that says `bytes`, that
many bytes of its own (a part's meshes, a picture's pixels), on a Unix socket in the renderer's folder (start.py).

A connection is one camera's, and opens with what it is for:

- `{"op": "status"}`: one answer, the renderer's `status` (renderer.py), and the connection is over.
- `{"op": "join", "scene": {"visual", "people", "samples"}, "part": {...}, "bytes": n}` and the drawn geoms' meshes
  (rtb/mujoco/geoms.py's export, as `.npz`): answered `{"joined": {...}}`, what drew it (renderer.py's `Joined`), or
  `{"refused": why}`. Then the world asks, each answered in turn:
  - `{"op": "draw", "cams": [...], "movers": {...}, "robot": [...], "t": t, "shots": {...}}`: answered
    `{"drawn": {"ms": ms}, "bytes": n}` and each view's pixels, RGB, its rows bottom first as OpenGL reads them, one
    view after another. Requested depth planes follow in view order as float32 metres, also bottom row first.
    A failure returns `{"failed": why}` and ends the connection.
  The camera's part goes when its connection closes.
- On either backend, a live draw request can include `frame_timing`, the previous frame's request-to-publication
  and drawing times divided by its frame period. This stays between the world, renderer and keeper.

A line is UTF-8 and at most `LINE_MOST` bytes; a renderer that cannot read one answers `{"refused": why}` and closes.
"""

from __future__ import annotations

import json
import math
import socket
from collections.abc import Sequence

from ..keeper.wire import bind, dial

SOCKET = "RTB_RENDER"  # in a world's container: the socket of the renderer its cameras draw with (start.py)
LINE_MOST = 1 << 20  # bytes of a line: the most a camera says in one is a few kilobytes
SEND_S = 30.0  # for the other end to take what is sent: it is on this machine


def pixel_layout(views: list[dict]):
    """Buffers in wire order. Extra RGB views retain their indices when depth is requested."""
    import numpy as np

    for v in views:
        yield (int(v["height"]), int(v["width"]), 3), np.uint8
    for v in views:
        if v.get("depth"):
            yield (int(v["height"]), int(v["width"])), np.float32


def unpack_pixels(layout, payload, *, bottom_up: bool):
    """Read exactly the negotiated planes. A missing view must never become a different sensor."""
    import numpy as np

    planes = []
    offset = 0
    for shape, dtype in layout:
        plane = np.frombuffer(payload, dtype, math.prod(shape), offset).reshape(shape)
        planes.append(plane[::-1] if bottom_up else plane)
        offset += plane.nbytes
    if offset != len(payload):
        raise ValueError("renderer sent extra data after the requested camera planes")
    return planes


class Closed(ConnectionError):
    """The other end closed the connection."""


class Pipe:
    """One connection, either end: `send` a line and its bytes, `receive` the next."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._buffer = bytearray()

    def send(self, message: dict, payload: Sequence[bytes | memoryview] = ()) -> None:
        if payload:
            message = {**message, "bytes": sum(memoryview(p).nbytes for p in payload)}
        self.sock.settimeout(SEND_S)
        self.sock.sendall(json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n")
        for part in payload:
            self.sock.sendall(memoryview(part).cast("B"))

    def receive(self, timeout_s: float | None = None) -> tuple[dict, bytearray | None]:
        """The next line, and its bytes where it says them; `Closed` where the other end has gone, `TimeoutError`
        where nothing came in `timeout_s`."""
        self.sock.settimeout(timeout_s)
        while (end := self._buffer.find(b"\n")) < 0:
            if len(self._buffer) > LINE_MOST:
                raise Closed("a line past any this wire carries")
            self._fill()
        message = json.loads(bytes(self._buffer[:end]).decode("utf-8"))
        del self._buffer[:end + 1]
        n = int(message.get("bytes") or 0)
        if not n:
            return message, None
        payload = bytearray(n)
        have = min(n, len(self._buffer))
        payload[:have] = self._buffer[:have]
        del self._buffer[:have]
        view = memoryview(payload)
        while have < n:
            got = self.sock.recv_into(view[have:], n - have)
            if not got:
                raise Closed("the other end closed the connection")
            have += got
        return message, payload

    def _fill(self) -> None:
        chunk = self.sock.recv(65536)
        if not chunk:
            raise Closed("the other end closed the connection")
        self._buffer += chunk

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def listen(path) -> socket.socket:
    """A socket listening at `path`, whatever was left there by a renderer before, that any user may connect to (a
    world's container runs as root, the host's tools as the user)."""
    import os

    sock = bind(path)
    os.chmod(path, 0o666)
    return sock


def connect(path, timeout_s: float = 5.0) -> Pipe:
    """A connection to the renderer at `path`. `OSError` where none listens there."""
    return Pipe(dial(path, timeout_s))
