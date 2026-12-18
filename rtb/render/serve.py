"""The renderer's door (renderer.py): the connections of the cameras that draw with it, over wire.py's socket, a
thread for each.

A connection is one camera's (wire.py's text): it says what it is for first, `FIRST_S` at the most. A camera's joins
its part to a scene, then asks for pictures one at a time for as long as it is open, each answered with the views'
pixels or why none were drawn; its part goes when it closes, however it closes (a world's container stopped closes
it). A picture that failed ends the connection: its camera has stopped (rtb/render/camera.py).
"""

from __future__ import annotations

import json
import math
import os
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Any

from ..moves import no_move
from . import wire
from .place_service import UNUSED_S as PLACE_UNUSED_S, PlacePool
from .renderer import Renderer
from .scene import Key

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


@dataclass
class _FilamentJoined:
    session: Any
    said: dict[str, Any]


def _start_filament(device: str, say: Callable[[str], None]) -> Any:
    """Initialize the process-wide Filament GPU service once before the door listens."""
    if device == "cpu":
        return None
    from . import filament

    if not filament.is_available():
        return None
    try:
        return filament.service()
    except Exception as exc:  # noqa: BLE001
        say(f"Filament startup failed, using mujoco.Renderer for Place cameras: {exc}")
        return None


class LayoutPool:
    """Shared-VRAM Filament PBR pool for live layout cameras (`op == "join"`) inside `rtb-render`.

    Routes standard perspective layout cameras (`house`, `office`, `depot`, `street`, `city`) through the same
    shared Filament GPU context as `PlacePool`, eliminating classic OpenGL cold-upload stalls and `scene_wait`
    drain waves while keeping classic OpenGL available for CPU, `RTB_RENDERER=classic`, `ortho`, and `shots`.
    """

    def __init__(self, renderer: Renderer, filament_service: Any, *, filament_image: str | None = None):
        self._renderer = renderer
        self._svc = filament_service
        self._filament_image = filament_image
        self._lock = threading.Lock()
        self._active: set[Any] = set()

    def can_serve(self, part: dict[str, Any]) -> bool:
        if self._svc is None or getattr(self._renderer, "device", "cpu") == "cpu":
            return False
        if os.environ.get("RTB_RENDERER", "").strip().lower() == "classic":
            return False
        return not part.get("ortho") and not part.get("shots")

    def join(self, scene: dict[str, Any], part: dict[str, Any], npz: bytes | None) -> _FilamentJoined:
        from .filament import FilamentLayoutSession

        key = Key(str(scene["visual"]), scene.get("people"), int(scene.get("samples", 4)))
        visual = self._renderer._folder(key.visual)
        people = self._renderer._folder(key.people)
        assert visual is not None
        session = FilamentLayoutSession(
            visual,
            people_dir=people,
            part=part,
            npz=npz,
            msaa=max(1, int(key.samples)),
            svc=self._svc,
        )
        with self._lock:
            self._active.add(session)
        gl = "mujoco.mjrf (Filament PBR shared)"
        if self._filament_image:
            gl = f"{gl} [{self._filament_image}]"
        said = {
            "device": self._renderer.device,
            "gl": gl,
            "bottom_up": False,
            "scene": {"key": key.said(), **session.world_stats},
            "part": session.stats,
        }
        return _FilamentJoined(session=session, said=said)

    def draw(self, joined: _FilamentJoined, poses: dict[str, Any]) -> tuple[float, list]:
        return joined.session.draw(poses)

    def leave(self, joined: _FilamentJoined) -> None:
        with self._lock:
            self._active.discard(joined.session)
        joined.session.close()

    def status(self) -> list[dict[str, Any]]:
        if self._svc is None or not hasattr(self._svc, "stats"):
            return []
        try:
            entries = self._svc.stats().get("world_entries", [])
        except Exception:  # noqa: BLE001
            return []
        gl = "mujoco.mjrf (Filament PBR shared)"
        if self._filament_image:
            gl = f"{gl} [{self._filament_image}]"
        return [{**entry, "gl": gl} for entry in entries]

    def free_unused(self) -> None:
        with self._lock:
            busy = bool(self._active)
        if not busy and self._svc is not None and hasattr(self._svc, "evict_unused"):
            try:
                self._svc.evict_unused(PLACE_UNUSED_S)
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        with self._lock:
            sessions = list(self._active)
            self._active.clear()
        for session in sessions:
            try:
                session.close()
            except Exception:  # noqa: BLE001
                pass


class Door:
    """`renderer`'s door at `path` (or receiving passed client FDs over `control_sock`), open from now until `close`."""

    def __init__(self, renderer: Renderer, path: Path, say: Callable[[str], None], *,
                 filament_image: str | None = None, control_sock: socket.socket | None = None):
        self.filament_image = filament_image
        self.renderer, self.path, self.say = renderer, Path(path), say
        device = getattr(renderer, "device", "gpu:0")
        filament_svc = _start_filament(device, say)
        self.place_pool = PlacePool(device=device, say=say, filament_service=filament_svc)
        self.layout_pool = LayoutPool(renderer, filament_svc, filament_image=filament_image)
        self._worker_mode = control_sock is not None
        self.sock = control_sock if control_sock is not None else wire.listen(self.path)
        self.lock = threading.Lock()
        self.frames: dict[wire.Pipe, deque[tuple[float, float, float]]] = {}
        self.open = 0  # connections open now
        self.last = time.monotonic()  # when the last one closed, or the door opened
        self.phase: DoorPhase = DoorPhase.LISTENING
        self.control_closed = threading.Event()
        renderer.idle_cleanup = self._free_unused
        target = self._accept_worker if self._worker_mode else self._accept
        self.thread = threading.Thread(target=target, daemon=True, name="renderer's door")
        self.thread.start()
        if self._worker_mode:
            self.sock.sendall(b"READY")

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
                self.layout_pool.free_unused()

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

    def _accept_worker(self) -> None:
        """Accept client connections passed via SCM_RIGHTS and answer out-of-band status queries on `self.sock`."""
        try:
            while True:
                try:
                    msg, fds, _, _ = socket.recv_fds(self.sock, 64, 1)
                except OSError:
                    return
                if not msg:
                    return
                if msg == b"S":
                    try:
                        self.sock.sendall(json.dumps(self.snapshot(), separators=(",", ":")).encode("utf-8"))
                    except OSError:
                        return
                    continue
                if msg == b"C" and fds:
                    conn = socket.socket(fileno=fds[0])
                    with self.lock:
                        if self.phase is not DoorPhase.LISTENING:
                            conn.close()
                            return
                        self.open += 1
                    threading.Thread(target=self._serve, args=(wire.Pipe(conn),), daemon=True, name="a camera").start()
        finally:
            self.control_closed.set()

    def _sample(self, pipe: wire.Pipe, request: dict) -> None:
        timing = request.get("frame_timing")
        if not (isinstance(timing, list) and len(timing) == 2
                and all(isinstance(v, (int, float)) and 0 <= v < math.inf for v in timing)):
            return
        with self.lock:
            if pipe not in self.frames:
                self.frames[pipe] = deque(maxlen=120)
            self.frames[pipe].append((time.monotonic(), *timing))

    def frame_metrics(self) -> tuple[float, float]:
        """Return `(max_latency_share, sum_drawing_share)` across active streams (per-stream p80)."""
        with self.lock:
            cutoff = time.monotonic() - WINDOW_S
            recent = [[(lat, draw) for t, lat, draw in samples if t >= cutoff] for samples in self.frames.values()]
        latency = drawing = 0.0
        for samples in recent:
            if len(samples) >= 5:
                index = math.ceil(.8 * len(samples)) - 1
                latencies, draws = zip(*samples)
                latency = max(latency, sorted(latencies)[index])
                drawing += sorted(draws)[index]
        return latency, drawing

    def frame_share(self) -> float | None:
        """Count drawing across streams. Queueing and encoding can overlap, so take the worst
        end-to-end latency separately. Use per-stream p80s to ignore an isolated spike."""
        latency, drawing = self.frame_metrics()
        return max(latency, drawing) or None

    def snapshot(self, *, exclude_self: bool = False) -> dict[str, Any]:
        """Read-only status snapshot (never touches the GPU thread or modifies connection state)."""
        st = self.renderer.status()
        st["scenes"] = [*st.get("scenes", []), *self.layout_pool.status()]
        st["place_scenes"] = self.place_pool.status()
        with self.lock:
            st["open"] = max(0, self.open - (1 if exclude_self else 0))
        latency, drawing = self.frame_metrics()
        if latency or drawing:
            st["latency_share"] = latency
            st["draw_share"] = drawing
            st["frame_share"] = max(latency, drawing)
        if self.filament_image:
            st["filament_image"] = self.filament_image
        return st

    def _serve(self, pipe: wire.Pipe) -> None:
        joined = None
        fjoined: _FilamentJoined | None = None
        place_key: str | None = None
        try:
            message, payload = pipe.receive(FIRST_S)
            op = message.get("op")
            if op == "status":
                pipe.send({"status": self.snapshot(exclude_self=True)})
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
            if self.layout_pool.can_serve(message["part"]):
                try:
                    fjoined = self.layout_pool.join(
                        message["scene"], message["part"], bytes(payload) if payload else None
                    )
                except ValueError as e:  # invalid visual path / missing cache: refuse cleanly
                    pipe.send({"refused": f"{type(e).__name__}: {e}"})
                    return
                except Exception as e:  # noqa: BLE001 (degrade to classic GL on Filament compile error)
                    self.say(f"Filament layout failed for {message['scene'].get('visual')!r}, using classic: {e}")
                    fjoined = None
                if fjoined is not None:
                    pipe.send({"joined": fjoined.said})
                    while True:
                        message, _ = pipe.receive(None)
                        if message.get("op") != "draw":
                            pipe.send({"failed": f"a camera asks for pictures here, not {message.get('op')!r}"})
                            return
                        try:
                            self._sample(pipe, message)
                            ms, planes = self.layout_pool.draw(fjoined, message)
                        except Exception as e:  # noqa: BLE001
                            pipe.send({"failed": f"{type(e).__name__}: {e}"})
                            return
                        pipe.send({"drawn": {"ms": round(ms, 3)}}, planes)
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
            if fjoined is not None:
                self.layout_pool.leave(fjoined)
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
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        self.layout_pool.close()
        self.place_pool.close()
