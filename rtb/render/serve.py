"""A renderer's worker: a process that draws (filament.py) for the cameras the door (pool.py) passes on. Over `control`
the door sends a camera's socket (`C`, by SCM_RIGHTS) or asks how the worker is (`S`). Each camera has a thread."""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import wire
from .filament import Engine, Session

FIRST_S = 10.0  # for a connection's first line
WINDOW_S = 2.0  # so that a camera that goes quiet stops counting


class Worker:
    """`root` is the render cache, which holds the worlds' pictures."""

    def __init__(self, engine: Engine, root: Path, control: socket.socket, say: Callable[[str], None]):
        self.engine, self.root, self.control, self.say = engine, root.resolve(), control, say
        self.lock = threading.Lock()
        self.frames: dict[wire.Pipe, deque[tuple[float, float, float]]] = {}  # each camera's, live or not

    def run(self) -> None:
        """Until the door closes `control`."""
        self.control.sendall(b"READY")
        while True:
            message, sockets, _, _ = socket.recv_fds(self.control, 64, 1)
            if not message:
                return
            if message == b"S":
                self.control.sendall(json.dumps(self.snapshot(), separators=(",", ":")).encode())
            elif sockets:
                pipe = wire.Pipe(socket.socket(fileno=sockets[0]))
                with self.lock:
                    self.frames[pipe] = deque(maxlen=120)
                threading.Thread(target=self._serve, args=(pipe,), daemon=True, name="a camera").start()

    def snapshot(self) -> dict:
        """`open` counts the cameras. `latency_share` (the worst's, from request to publication) and `draw_share` (all
        together) are shares of a frame's period, by each camera's 80th percentile, to pass over one slow frame."""
        with self.lock:
            since = time.monotonic() - WINDOW_S
            recent = [[(late, draw) for t, late, draw in frames if t >= since] for frames in self.frames.values()]
        latency = drawing = 0.0
        for frames in recent:
            if len(frames) >= 5:
                late, draw = (sorted(column)[math.ceil(.8 * len(frames)) - 1] for column in zip(*frames))
                latency, drawing = max(latency, late), drawing + draw
        return {"open": len(recent), "latency_share": latency, "draw_share": drawing}

    def _timed(self, pipe: wire.Pipe, timing) -> None:
        if (isinstance(timing, list) and len(timing) == 2
                and all(isinstance(v, (int, float)) and 0 <= v < math.inf for v in timing)):
            with self.lock:
                self.frames[pipe].append((time.monotonic(), *timing))

    def _join(self, message: dict, payload) -> Session:
        path = (self.root / str(message["world"])).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"{message['world']} is outside the render cache")
        models, at = [], 0
        for size in message["sizes"]:
            models.append(bytes(memoryview(payload)[at:at + size]))
            at += size
        return Session(self.engine, path, models)

    def _serve(self, pipe: wire.Pipe) -> None:
        session = None
        try:
            message, payload = pipe.receive(FIRST_S)
            views = message["views"]
            try:
                session = self._join(message, payload)
            except Exception as why:  # noqa: BLE001 (said to the camera, which stops with it)
                pipe.send({"refused": f"{type(why).__name__}: {why}"})
                return
            del payload
            pipe.send({"joined": session.said})
            while True:
                message, payload = pipe.receive(None)
                try:
                    self._timed(pipe, message.get("frame_timing"))
                    poses = np.frombuffer(payload or b"").reshape(-1, 7)
                    ms, planes = session.draw(poses, [{**v, "pose": c} for v, c in zip(views, message["cams"], strict=True)])
                except Exception as why:  # noqa: BLE001 (likewise)
                    pipe.send({"failed": f"{type(why).__name__}: {why}"})
                    return
                pipe.send({"drawn": {"ms": round(ms, 3)}}, planes)
        except wire.Closed:
            pass
        except (OSError, TimeoutError, ValueError, KeyError) as why:
            self.say(f"a camera's connection ended: {type(why).__name__}: {why}")
        finally:
            if session is not None:
                session.close()
            pipe.close()
            with self.lock:
                del self.frames[pipe]
