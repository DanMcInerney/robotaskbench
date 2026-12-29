"""What a world and its renderer say to each other over a Unix socket: a UTF-8 JSON line, then, where it says `bytes`,
that many bytes. A connection is one camera's, and its things go when it closes. It opens with one of

- `{"op": "status"}`: the renderer's status, and that is all.
- `{"op": "join", "world": its picture's path in the render cache, "views": [...], "sizes": [...]}` and the trial's
  models, of those sizes: `{"joined": {"device", "gl"}}` or `{"refused": why}`. Then each `{"op": "draw", "cams":
  [...]}` and the models' bodies' poses (7 float64 each) is answered `{"drawn": {"ms": ms}}` and the pixels
  (`pixel_layout`, top row first), or `{"failed": why}` and the end. A live camera adds `frame_timing`: the last frame's
  time from request to publication and its drawing time, each over the frame's period.
"""

from __future__ import annotations

import json
import math
import socket
from collections.abc import Sequence

from ..keeper.wire import bind, dial

SOCKET = "RTB_RENDER"  # in a world's container: the renderer's socket
LINE_MOST = 1 << 20  # bytes, of a line: a camera's longest is a few kilobytes
SEND_S = 30.0  # for the other end to take what is sent


def pixel_layout(views: list[dict]):
    """The pictures' shapes in the order they are sent: each view's RGB, then the depths asked for (float32 metres)."""
    import numpy as np

    for v in views:
        yield (int(v["height"]), int(v["width"]), 3), np.uint8
    for v in views:
        if v.get("depth"):
            yield (int(v["height"]), int(v["width"])), np.float32


def unpack_pixels(layout, payload) -> list:
    """The planes of `layout`, exactly: a missing view must never become another sensor's."""
    import numpy as np

    planes, offset = [], 0
    for shape, dtype in layout:
        plane = np.frombuffer(payload, dtype, math.prod(shape), offset).reshape(shape)
        planes.append(plane)
        offset += plane.nbytes
    if offset != len(payload):
        raise ValueError("renderer sent extra data after the requested camera planes")
    return planes


class Closed(ConnectionError):
    """The other end has gone."""


class Pipe:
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
        """The next line, and its bytes: `Closed` where the other end has gone, `TimeoutError` where nothing came."""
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
        self.sock.close()


def listen(path) -> socket.socket:
    """A socket at `path` that any user may connect to: a world's container runs as root, the host's tools don't."""
    import os

    sock = bind(path)
    os.chmod(path, 0o666)
    return sock


def connect(path, timeout_s: float = 5.0) -> Pipe:
    """`OSError` where none listens at `path`."""
    return Pipe(dial(path, timeout_s))


def status(path) -> dict | None:
    """The `status` (pool.py) of the renderer at `path`, or None where none answers."""
    try:
        pipe = connect(path, 2.0)
    except OSError:
        return None
    try:
        pipe.send({"op": "status"})
        answer, _ = pipe.receive(5.0)
        return answer.get("status")
    except (OSError, ValueError, Closed, TimeoutError):
        return None
    finally:
        pipe.close()
