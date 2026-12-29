"""The renderer's door: one device's socket, and the worker processes behind it (serve.py).

A process draws one world well (filament.py). Measured, with 16 cameras of 8 worlds: the 95th percentile was 17 ms late
with a world to a worker, 174 ms with two. So a camera goes to a worker with none, the one that drew its world last if
it can, else to the least busy that draws its world. All workers start before the door opens, one a CPU where the GPU's
memory holds them: to start or end one holds the driver, and froze live cameras for 0.4 s.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..hosts import gpus
from . import health, wire
from .serve import FIRST_S

WORKER_START_S = 30.0  # within start.START_S
STATUS_S = 1.0
WORKER_MB = 2000.0  # of the GPU's free memory: a heavy world and its trials' things
CPUS_A_WORKER = 4  # on the CPU, whose rasteriser has threads of its own


@dataclass(eq=False)
class _Worker:
    control: socket.socket
    process: subprocess.Popen
    turn: threading.Lock = field(default_factory=threading.Lock)  # held for a question and its answer on `control`
    world: str = ""  # its last camera's
    open: int = 0  # cameras
    late: float = 0.0  # serve.py's `latency_share`
    draw: float = 0.0  # and its `draw_share`

    def ask(self) -> dict | None:
        with self.turn:
            try:
                self.control.setblocking(False)
                try:
                    while self.control.recv(65536):
                        pass  # an answer too late for its question
                except BlockingIOError:
                    pass
                self.control.settimeout(STATUS_S)
                self.control.sendall(b"S")
                return json.loads(self.control.recv(65536) or b"null")
            except (OSError, ValueError):
                return None

    def end(self) -> None:
        self.control.close()
        self.process.terminate()
        try:
            self.process.wait(5.0)
        except subprocess.TimeoutExpired:
            self.process.kill()


def spawn(path: Path, device: str, control: socket.socket) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", "rtb.render", str(path), "--device", device, "--worker-fd",
                             str(control.fileno())], pass_fds=(control.fileno(),))


class Door:
    def __init__(self, path: Path, device: str, say: Callable[[str], None], *, workers: int | None = None, spawn=spawn):
        self.path, self.device, self.say = Path(path), device, say
        self.lock = threading.Lock()
        self.busy = 0.0  # the GPU's use, 0 to 1
        begun = []
        for _ in range(workers or self._fitting()):
            ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            with theirs:
                begun.append(_Worker(ours, spawn(self.path, device, theirs)))
        self.workers, until = [], time.monotonic() + WORKER_START_S
        for worker in begun:
            try:
                worker.control.settimeout(max(0.01, until - time.monotonic()))
                ready = worker.control.recv(64) == b"READY"
            except OSError:
                ready = False
            if ready:
                self.workers.append(worker)
            else:
                say("a renderer worker did not start")
                worker.end()
        if not self.workers:
            raise RuntimeError(f"no renderer worker started: {self.path.with_suffix('.log')} says why")
        self.last = time.monotonic()  # when a camera was last here, or could first come
        self.sock = wire.listen(self.path)
        threading.Thread(target=self._accept, daemon=True, name="the renderer's door").start()

    def _gpu(self) -> dict:
        gpu = gpus.named(self.device)
        try:
            return (health.gpu_now(gpu.smi) if gpu is not None and gpu.smi is not None else None) or {}
        except Exception:  # noqa: BLE001 (its driver's tool is silent: the frames' own times still tell)
            return {}

    def _fitting(self) -> int:
        cpus = os.cpu_count() or 1
        if self.device == gpus.CPU:
            return max(1, cpus // CPUS_A_WORKER)
        return max(1, min(cpus, int((self._gpu().get("free_mb", 0.0) - health.min_free_mb()) // WORKER_MB)))

    def _accept(self) -> None:
        while True:
            try:
                camera, _ = self.sock.accept()
            except OSError:  # closed
                return
            threading.Thread(target=self._pass_on, args=(camera,), daemon=True, name="a connection").start()

    def _pass_on(self, camera: socket.socket) -> None:
        with camera:
            try:
                message = _first_line(camera)
                if message.get("op") == "join":
                    worker = self._choose(str(message["world"]))
                    with worker.turn:
                        worker.control.settimeout(STATUS_S)
                        socket.send_fds(worker.control, [b"C"], [camera.fileno()])
                else:
                    pipe = wire.Pipe(camera)
                    pipe.receive(FIRST_S)  # what is left unread as a socket closes takes the answer with it
                    pipe.send({"status": self.status()} if message.get("op") == "status" else
                              {"refused": f"a connection opens with status or join, not {message.get('op')!r}"})
            except (OSError, ValueError, KeyError, RuntimeError) as why:
                self.say(f"a camera was not passed on: {type(why).__name__}: {why}")

    def _choose(self, world: str) -> _Worker:
        with self.lock:
            if not self.workers:
                raise RuntimeError("every renderer worker has ended")
            worker = min(self.workers, key=lambda w: (w.open > 0 and w.world != world, w.open, w.world != world))
            worker.world, worker.open, self.last = world, worker.open + 1, time.monotonic()
            return worker

    def status(self) -> dict:
        with self.lock:
            return {"device": self.device, "workers": len(self.workers), "open": sum(w.open for w in self.workers),
                    "worlds": sorted({w.world for w in self.workers if w.open})}

    def frame_share(self) -> float | None:
        """How much of a frame's period the pictures take, for the keeper: the most of the worst camera's latency, the
        busiest worker's drawing and the GPU's use. None with no live camera."""
        with self.lock:
            most = max((max(w.late, w.draw) for w in self.workers), default=0.0)
        return max(most, self.busy) if most else None

    def idle(self, idle_s: float) -> bool:
        """Whether to end: no camera for `idle_s`, or no worker left. Asked each second, it looks at the workers too."""
        for worker in list(self.workers):
            asked = time.monotonic()
            said = worker.ask()
            with self.lock:
                if worker.process.poll() is not None:
                    self.say("a renderer worker has ended")
                    self.workers.remove(worker)
                elif said is not None and self.last < asked:  # a camera on its way there isn't in its count yet
                    worker.open, worker.late, worker.draw = said["open"], said["latency_share"], said["draw_share"]
        self.busy = float(self._gpu().get("util") or 0.0) / 100
        with self.lock:
            if any(w.open for w in self.workers):
                self.last = time.monotonic()
            return not self.workers or time.monotonic() - self.last >= idle_s

    def close(self) -> None:
        self.sock.close()
        self.path.unlink(missing_ok=True)
        for worker in self.workers:
            worker.end()


def _first_line(camera: socket.socket) -> dict:
    """A connection's first line, left there (`MSG_PEEK`) for its worker."""
    until = time.monotonic() + FIRST_S
    while time.monotonic() < until:
        camera.settimeout(max(0.01, until - time.monotonic()))
        seen = camera.recv(wire.LINE_MOST, socket.MSG_PEEK)
        if not seen:
            raise wire.Closed("the other end closed the connection")
        if (end := seen.find(b"\n")) >= 0:
            return json.loads(seen[:end])
        time.sleep(0.001)
    raise TimeoutError("no first line")
