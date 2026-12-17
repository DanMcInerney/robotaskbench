"""The renderer's door (renderer.py): the connections of the cameras that draw with it, over wire.py's socket, a
thread for each.

A connection is one camera's (wire.py's text): it says what it is for first, `FIRST_S` at the most. A camera's joins
its part to a scene, then asks for pictures one at a time for as long as it is open, each answered with the views'
pixels or why none were drawn; its part goes when it closes, however it closes (a world's container stopped closes
it). A picture that failed ends the connection: its camera has stopped (rtb/render/camera.py).
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from enum import Enum, auto
from pathlib import Path

from ..moves import no_move
from . import wire
from .place_service import PlacePool
from .renderer import Renderer

FIRST_S = 10.0  # for a connection's first line
WINDOW_S = 2.0  # recent live frames only, even if a camera goes quiet without disconnecting


class DoorPhase(Enum):
    """Explicit lifecycle phase of a renderer `Door`."""

    LISTENING = auto()
    CLOSING = auto()
    CLOSED = auto()


_DOOR_NEXT: dict[DoorPhase, frozenset[DoorPhase]] = {
    DoorPhase.LISTENING: frozenset({DoorPhase.CLOSING, DoorPhase.CLOSED}),
    DoorPhase.CLOSING: frozenset({DoorPhase.CLOSED}),
    DoorPhase.CLOSED: frozenset(),
}


class Door:
    """`renderer`'s door at `path`, open from now until `close`. `say` hears what goes wrong."""

    def __init__(self, renderer: Renderer, path: Path, say: Callable[[str], None], *,
                 filament_image: str | None = None):
        self.filament_image = filament_image
        self.renderer, self.path, self.say = renderer, Path(path), say
        self.place_pool = PlacePool(device=getattr(renderer, "device", "gpu:0"), say=say)
        self.sock = wire.listen(self.path)
        self.lock = threading.Lock()
        self.frames: dict[wire.Pipe, deque[tuple[float, float, float]]] = {}
        self.open = 0  # connections open now
        self.last = time.monotonic()  # when the last one closed, or the door opened
        self.phase: DoorPhase = DoorPhase.LISTENING
        renderer.idle_cleanup = self._free_unused
        self.thread = threading.Thread(target=self._accept, daemon=True, name="renderer's door")
        self.thread.start()

    @property
    def closing(self) -> bool:
        return self.phase is not DoorPhase.LISTENING

    def _to(self, new: DoorPhase) -> None:
        if new not in _DOOR_NEXT[self.phase]:
            raise no_move("Door", self.phase, new)
        self.phase = new

    def _free_unused(self) -> None:
        """Both backends share one device. The accept lock covers the last check through teardown,
        including a connection still negotiating its first frame. The stall watch runs regardless."""
        with self.lock:
            if not self.open and not self.closing:
                self.renderer.free_unused()
                self.place_pool.free_unused()

    def close_if_idle(self, idle_s: float) -> bool:
        """Closed where no connection has been open for `idle_s`, in one move with that looked at: a camera that
        connects as it closes is closed at once, and its world's start fails as the machine's (rtb/core/voids.py's
        `camera_failed`), to be played again with a renderer started anew (start.py)."""
        with self.lock:
            if self.phase is not DoorPhase.LISTENING or self.open or time.monotonic() - self.last < idle_s:
                return False
            self._to(DoorPhase.CLOSING)
        self.close()
        return True

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:  # closed
                return
            with self.lock:
                if self.phase is not DoorPhase.LISTENING:
                    conn.close()
                    return
                self.open += 1
            threading.Thread(target=self._serve, args=(wire.Pipe(conn),), daemon=True, name="a camera").start()

    def _sample(self, pipe: wire.Pipe, request: dict) -> None:
        timing = request.get("frame_timing")
        if not (isinstance(timing, list) and len(timing) == 2
                and all(isinstance(v, (int, float)) and 0 <= v < math.inf for v in timing)):
            return
        with self.lock:
            if pipe not in self.frames:
                self.frames[pipe] = deque(maxlen=120)
            self.frames[pipe].append((time.monotonic(), *timing))

    def frame_share(self) -> float | None:
        """Count drawing across streams. Queueing and encoding can overlap, so take the worst
        end-to-end latency separately. Use per-stream p80s to ignore an isolated spike."""
        with self.lock:
            cutoff = time.monotonic() - WINDOW_S
            recent = [[(lat, draw) for t, lat, draw in samples if t >= cutoff] for samples in self.frames.values()]
        latency = drawing = 0.
        for samples in recent:
            if len(samples) >= 5:
                index = math.ceil(.8 * len(samples)) - 1
                latencies, draws = zip(*samples)
                latency = max(latency, sorted(latencies)[index])
                drawing += sorted(draws)[index]
        return max(latency, drawing) or None

    def _serve(self, pipe: wire.Pipe) -> None:
        joined = None
        place_key: str | None = None
        try:
            message, payload = pipe.receive(FIRST_S)
            op = message.get("op")
            if op == "status":
                st = self.renderer.status()
                st["place_scenes"] = self.place_pool.status()
                if self.filament_image:
                    st["filament_image"] = self.filament_image
                pipe.send({"status": st})
                return
            if op == "preload":
                pipe.send({"preloading": self.renderer.preload(message["scene"])})
                return
            if op == "join_place":
                key = str(message["key"])
                hide_geoms = message.get("hide_geoms") or []
                try:
                    said = self.place_pool.acquire(key, bytes(payload) if payload else None, hide_geoms)
                    if said is None:
                        pipe.send({"need_model": True})
                        msg2, payload = pipe.receive(60.0)
                        if msg2.get("op") != "place_model" or not payload:
                            pipe.send({"refused": "expected place_model payload"})
                            return
                        said = self.place_pool.acquire(key, bytes(payload), hide_geoms)
                    del payload
                except Exception as e:  # noqa: BLE001
                    pipe.send({"refused": f"{type(e).__name__}: {e}"})
                    return
                place_key = key
                if self.filament_image and "Filament" in said["gl"]:
                    said = {**said, "gl": f"{said['gl']} [{self.filament_image}]"}
                pipe.send({"joined_place": said})
                while True:
                    req, _ = pipe.receive(None)
                    if req.get("op") != "draw_place":
                        pipe.send({"failed": f"expected draw_place, got {req.get('op')!r}"})
                        return
                    try:
                        self._sample(pipe, req)
                        ms, planes = self.place_pool.draw(
                            place_key,
                            qpos=req["qpos"],
                            mocap_pos=req.get("mocap_pos"),
                            mocap_quat=req.get("mocap_quat"),
                            views=req["views"],
                            t=float(req["t"]),
                        )
                    except Exception as e:  # noqa: BLE001
                        pipe.send({"failed": f"{type(e).__name__}: {e}"})
                        return
                    pipe.send({"drawn_place": {"ms": round(ms, 3)}}, planes)
            if op != "join":
                pipe.send({"refused": f"a connection opens with status, preload, join, or join_place, not {op!r}"})
                return
            try:
                joined = self.renderer.join(message["scene"], message["part"], bytes(payload) if payload else None)
            except Exception as e:  # noqa: BLE001 (said to the camera, which stops with it)
                pipe.send({"refused": f"{type(e).__name__}: {e}"})
                return
            pipe.send({"joined": joined.said})
            while True:
                message, _ = pipe.receive(None)  # a camera asks when its world wants a picture
                if message.get("op") != "draw":
                    pipe.send({"failed": f"a camera asks for pictures here, not {message.get('op')!r}"})
                    return
                try:
                    self._sample(pipe, message)
                    ms = self.renderer.draw(joined, message)
                except Exception as e:  # noqa: BLE001 (said to the camera, which stops with it)
                    pipe.send({"failed": f"{type(e).__name__}: {e}"})
                    return
                pipe.send({"drawn": {"ms": round(ms, 3)}}, joined.part.out)
        except wire.Closed:
            pass  # its camera closed it
        except (OSError, TimeoutError, ValueError, KeyError) as e:
            self.say(f"a camera's connection ended: {type(e).__name__}: {e}")
        finally:
            if joined is not None:
                self.renderer.leave(joined)
            if place_key is not None:
                self.place_pool.release(place_key)
            pipe.close()
            with self.lock:
                self.frames.pop(pipe, None)
                self.open -= 1
                self.last = time.monotonic()

    def close(self) -> None:
        """No more connections taken."""
        with self.lock:
            if self.phase is not DoorPhase.CLOSED:
                self._to(DoorPhase.CLOSED)
        try:
            self.sock.close()
        except OSError:
            pass
        self.place_pool.close()
