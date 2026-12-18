"""World-sharded multi-process worker router for `rtb-render` (`rtb/render/pool.py`).

MuJoCo's `mjrf.Context` holds one active `mjrf.Scene` per process. `RouterDoor` listens on the device's
single Unix socket (`gpu0.sock`) and manages up to `max_workers` independent `rtb.render --worker-fd`
subprocesses connected over private `AF_UNIX` `SOCK_SEQPACKET` control pairs:

- **Zero client protocol changes:** on incoming connections, the router peeks the first JSON line
  (`MSG_PEEK`, zero bytes consumed) and hands the live client socket FD straight to the chosen worker via
  `SCM_RIGHTS` (`socket.send_fds`). Clients talk directly to their worker with zero proxy hops, zero
  sibling `.wN.sock` files on disk, and zero double-transmitted mesh/model payloads.
- **Live loaded-world affinity & memory-gated sharding:** routing inspects what each worker currently holds
  in `scenes` / `place_scenes` (refreshed by `poll()`), never an ever-growing history set, so same-world
  trials share one cached `mjrf.Scene` while distinct worlds spread across workers spawned lazily whenever
  live GPU/unified memory has headroom (or up to an explicit `max_workers` ceiling). If one worker saturates
  on a hot world (`>= WORKER_SPILL_SHARE`) and memory allows, new clients spill to another worker instead of
  queuing behind it.
- **Read-only `status()` & real GPU pressure:** `status()` reads cached worker snapshots without touching
  workers or reaping; `frame_share()` combines `max(latency)`, `max(per_worker_draw)`, and live GPU
  utilization so parallel workers do not double-count CPU encoding time across cores.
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
from typing import Any

from ..hosts import gpus
from ..moves import no_move
from . import health, wire
from .place_service import UNUSED_S as WORKER_IDLE_S
from .serve import _DOOR_NEXT, FIRST_S, DoorPhase

WORKER_START_S = 30.0  # fits inside start.START_S (60 s) so worker 0 boot cannot outlive ensure()
STATUS_TIMEOUT_S = 1.0
WORKER_HEADROOM_MB = 2000.0  # VRAM/unified-RAM reserve per newly spawned worker (matches heavy world scenes)
WORKER_ALLOC_S = 5.0  # window during which a newly spawned worker's scene allocation may not show in gpu_state yet
GPU_PROBE_TTL_S = 2.0  # refresh cached GPU telemetry on spawn decisions if older than this
WORKER_SPILL_SHARE = 0.50  # spill a hot world onto a second worker once its worker passes this load
WORKER_SPAWN_COOLDOWN_S = 10.0  # cool off dynamic worker spawns after a worker fails to boot (e.g. Vulkan context cap)


@dataclass
class _WorkerSlot:
    slot_id: int
    ctrl: socket.socket
    proc: Any = None
    ctrl_lock: threading.Lock = field(default_factory=threading.Lock)
    ready: threading.Event = field(default_factory=threading.Event)
    error: str | None = None
    loaded: set[str] = field(default_factory=set)  # live loaded world keys (synced from worker snapshots)
    loading: dict[str, float] = field(default_factory=dict)  # in-flight routed keys until worker reflects them
    open: int = 0
    latency_share: float = 0.0
    draw_share: float = 0.0
    scenes: list[dict[str, Any]] = field(default_factory=list)
    place_scenes: list[dict[str, Any]] = field(default_factory=list)
    born_at: float = field(default_factory=time.monotonic)
    last_active: float = field(default_factory=time.monotonic)
    last_routed: float = field(default_factory=time.monotonic)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def keys(self) -> set[str]:
        return self.loaded | self.loading.keys()


def _peek_header(conn: socket.socket, timeout_s: float = FIRST_S) -> dict[str, Any]:
    """Peek the first newline-delimited JSON header without consuming any bytes from `conn`."""
    conn.settimeout(timeout_s)
    deadline = time.monotonic() + timeout_s
    while True:
        buf = conn.recv(wire.LINE_MOST, socket.MSG_PEEK)
        if not buf:
            raise wire.Closed("the other end closed the connection")
        end = buf.find(b"\n")
        if end >= 0:
            return json.loads(buf[:end].decode("utf-8"))
        if len(buf) >= wire.LINE_MOST:
            raise wire.Closed("a line past any this wire carries")
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("timed out waiting for header line")
        conn.settimeout(min(0.05, left))
        time.sleep(0.001)


def _world_key(op: str, message: dict[str, Any]) -> str:
    if op == "join_place":
        return f"place:{str(message['key'])[:16]}"
    part = message.get("part") or {}
    if part.get("ortho") or part.get("shots"):
        return "classic"
    scene = message.get("scene") or {}
    return f"layout:{Path(str(scene.get('visual', ''))).name}"


def _loaded_keys_from(st: dict[str, Any]) -> set[str]:
    """Derive live loaded world keys directly from a worker's status snapshot."""
    keys: set[str] = set()
    for sc in st.get("scenes") or ():
        if k := sc.get("key"):
            # Classic keys look like "visuals/house-..., 4 samples"; Filament keys are the visual folder basename
            keys.add(f"layout:{Path(str(k).partition(',')[0]).name}")
    for ps in st.get("place_scenes") or ():
        if k := ps.get("key"):
            keys.add(f"place:{str(k)[:16]}")
    return keys


def _default_gpu_probe(device: str) -> dict[str, float] | None:
    """Live GPU telemetry for `device` (`free_mb`, `used_mb`, `util`, `temp_c`), or None if unavailable."""
    try:
        gpu = gpus.named(device)
    except Exception:  # noqa: BLE001
        return None
    if gpu is None or gpu.smi is None:
        return None
    try:
        return health.gpu_state(gpu.smi)
    except Exception:  # noqa: BLE001
        return None


class RouterDoor:
    """Multi-worker sharded renderer door listening at `path` (drop-in peer of `serve.Door`)."""

    def __init__(
        self,
        path: Path,
        device: str,
        say: Callable[[str], None],
        *,
        max_workers: int | None = None,
        filament_image: str | None = None,
        worker_idle_s: float = WORKER_IDLE_S,
        spawn_worker: Callable[[int, socket.socket], Any] | None = None,
        gpu_probe: Callable[[], dict[str, float] | None] | None = None,
        min_free_mb: Callable[[], float] | None = None,
    ):
        self.path = Path(path)
        self.device = str(device)
        self.say = say
        self.max_workers: int | None = None if max_workers is None else max(1, int(max_workers))
        self.filament_image = filament_image
        self.worker_idle_s = float(worker_idle_s)
        self._spawn_worker = spawn_worker or self._default_spawn
        self._gpu_probe = gpu_probe or (lambda: _default_gpu_probe(self.device))
        self._min_free_mb = min_free_mb or health.min_free_mb

        self.lock = threading.Lock()
        self.slots: dict[int, _WorkerSlot] = {}
        self.open = 0
        self.last = time.monotonic()
        self.phase: DoorPhase = DoorPhase.LISTENING
        self._gpu_free_mb: float | None = None
        self._gpu_util: float | None = None
        self._gpu_probed_at: float = 0.0
        self._spawn_blocked_until: float = 0.0

        # Pre-start worker 0 BEFORE listening so live cameras never pay for GPU initialization.
        slot0 = self._alloc_slot(0)
        self.slots[0] = slot0
        self._boot_slot(slot0)
        if slot0.error is not None:
            self._terminate_slot(slot0)
            self.slots.clear()
            raise RuntimeError(f"renderer worker 0 failed to start: {slot0.error}")
        self._refresh_gpu()

        self.sock = wire.listen(self.path)
        self.thread = threading.Thread(target=self._accept, daemon=True, name="renderer's router")
        self.thread.start()

    @property
    def closing(self) -> bool:
        return self.phase is not DoorPhase.LISTENING

    def _to(self, new: DoorPhase) -> None:
        if new not in _DOOR_NEXT[self.phase]:
            raise no_move("RouterDoor", self.phase, new)
        self.phase = new

    def _alloc_slot(self, slot_id: int) -> _WorkerSlot:
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        slot = _WorkerSlot(slot_id=slot_id, ctrl=parent_sock)
        slot._child_sock = child_sock  # type: ignore[attr-defined]
        return slot

    def _default_spawn(self, slot_id: int, child_sock: socket.socket) -> subprocess.Popen:
        fd = child_sock.fileno()
        cmd = [
            sys.executable, "-m", "rtb.render", str(self.path),
            "--device", self.device, "--worker-fd", str(fd),
        ]
        if self.filament_image:
            cmd.extend(["--filament-image", self.filament_image])
        try:
            return subprocess.Popen(cmd, env=os.environ.copy(), pass_fds=(fd,))
        finally:
            child_sock.close()

    def _boot_slot(self, slot: _WorkerSlot) -> None:
        child_sock: socket.socket = slot._child_sock  # type: ignore[attr-defined]
        delattr(slot, "_child_sock")
        try:
            slot.proc = self._spawn_worker(slot.slot_id, child_sock)
            slot.ctrl.settimeout(WORKER_START_S)
            ready = slot.ctrl.recv(64)
            if ready != b"READY":
                rc = slot.proc.poll()
                slot.error = f"worker {slot.slot_id} did not signal READY (got {ready!r}, rc={rc})"
                return
        except Exception as exc:  # noqa: BLE001
            slot.error = f"worker {slot.slot_id} failed to start: {exc}"
        finally:
            slot.ready.set()

    def _query_slot(self, slot: _WorkerSlot) -> dict[str, Any] | None:
        with slot.ctrl_lock:
            try:
                slot.ctrl.settimeout(STATUS_TIMEOUT_S)
                slot.ctrl.sendall(b"S")
                raw = slot.ctrl.recv(65536)
            except OSError:
                return None
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError:
            return None

    def _handoff(self, slot: _WorkerSlot, conn: socket.socket) -> None:
        with slot.ctrl_lock:
            slot.ctrl.settimeout(STATUS_TIMEOUT_S)
            socket.send_fds(slot.ctrl, [b"C"], [conn.fileno()])

    @staticmethod
    def _apply_snapshot(slot: _WorkerSlot, st: dict[str, Any], now: float, *, queried_at: float) -> None:
        slot.latency_share = float(st.get("latency_share") or 0.0)
        slot.draw_share = float(st.get("draw_share") or 0.0)
        slot.scenes = list(st.get("scenes") or ())
        slot.place_scenes = list(st.get("place_scenes") or ())
        slot.loaded = _loaded_keys_from(st)
        if slot.last_routed <= queried_at:
            slot.open = int(st.get("open", 0))
            if slot.open == 0:
                slot.loading.clear()
            else:
                for k in [k for k, ts in slot.loading.items() if k in slot.loaded or (now - ts) > WORKER_START_S]:
                    del slot.loading[k]
        if slot.open > 0:
            slot.last_active = now

    def _terminate_slot(self, slot: _WorkerSlot) -> None:
        try:
            slot.ctrl.close()
        except OSError:
            pass
        proc = slot.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:  # noqa: BLE001
                    pass

    def _prune_dead_locked(self) -> None:
        dead = [sid for sid, s in self.slots.items() if s.ready.is_set() and not s.alive()]
        for sid in dead:
            slot = self.slots.pop(sid)
            self.say(f"pruning exited renderer worker {sid}")
            try:
                slot.ctrl.close()
            except OSError:
                pass

    def _refresh_gpu(self) -> None:
        """Query live GPU free memory and utilization off the draw path."""
        try:
            info = self._gpu_probe()
        except Exception:  # noqa: BLE001
            info = None
        now = time.monotonic()
        with self.lock:
            self._gpu_probed_at = now
            if info is None:
                self._gpu_free_mb = None
                self._gpu_util = None
            else:
                free = info.get("free_mb")
                util = info.get("util")
                self._gpu_free_mb = float(free) if free is not None else None
                self._gpu_util = float(util) if util is not None else None

    def _can_spawn_locked(self, now: float) -> bool:
        """Whether another worker fits: explicit `max_workers` ceiling, or live free GPU/unified memory."""
        if not self.slots:
            return True
        if now < self._spawn_blocked_until:
            return False
        if self.max_workers is not None:
            return len(self.slots) < self.max_workers
        if self._gpu_free_mb is None:
            return False
        # Reserve headroom for recently spawned workers whose scene allocations may not appear in telemetry yet.
        pending = sum(
            1 for s in self.slots.values()
            if s.slot_id > 0 and (not s.ready.is_set() or (now - s.born_at) < WORKER_ALLOC_S)
        )
        effective_free = self._gpu_free_mb - pending * WORKER_HEADROOM_MB
        return effective_free >= self._min_free_mb() + WORKER_HEADROOM_MB

    def _fallback_slot_locked(self, world_key: str, now: float) -> _WorkerSlot | None:
        """Pick the best ready, alive worker when a newly spawned worker fails to boot."""
        self._prune_dead_locked()
        ready = [s for s in self.slots.values() if s.ready.is_set() and s.alive()]
        if not ready:
            return None
        matches = [s for s in ready if world_key in s.keys()]
        target = (
            min(matches, key=lambda s: (max(s.draw_share, s.latency_share), s.open, s.slot_id))
            if matches else
            min(ready, key=lambda s: (s.open, max(s.draw_share, s.latency_share), len(s.keys()), s.last_routed))
        )
        if world_key != "classic":
            target.loading[world_key] = now
        target.last_routed = target.last_active = now
        target.open += 1
        return target

    def _next_slot_id_locked(self) -> int:
        sid = 0
        while sid in self.slots:
            sid += 1
        return sid

    def _select_slot(self, world_key: str) -> _WorkerSlot:
        """Pick or spawn the worker for `world_key` using live loaded worlds and free GPU memory."""
        if self.max_workers is None:
            with self.lock:
                stale = (time.monotonic() - self._gpu_probed_at) >= GPU_PROBE_TTL_S
            if stale:
                self._refresh_gpu()
        now = time.monotonic()
        boot_slot: _WorkerSlot | None = None
        wait_slot: _WorkerSlot | None = None
        with self.lock:
            self._prune_dead_locked()

            def _use_existing(target: _WorkerSlot, record_key: bool = True) -> _WorkerSlot:
                nonlocal wait_slot
                if record_key:
                    target.loading[world_key] = now
                target.last_routed = target.last_active = now
                target.open += 1
                wait_slot = target if not target.ready.is_set() else None
                return target

            def _spawn_new() -> _WorkerSlot:
                nonlocal boot_slot
                next_id = self._next_slot_id_locked()
                boot_slot = self._alloc_slot(next_id)
                boot_slot.loading[world_key] = now
                boot_slot.last_routed = boot_slot.last_active = now
                boot_slot.open = 1
                self.slots[next_id] = boot_slot
                return boot_slot

            idle_empty = next(
                (s for s in sorted(self.slots.values(), key=lambda x: x.slot_id)
                 if s.open == 0 and not s.keys()),
                None,
            )

            # 1. Classic GL overlays (ortho / shots) stay pinned to slot 0
            if world_key == "classic" and 0 in self.slots:
                slot = _use_existing(self.slots[0], record_key=False)
            else:
                # 2. Sticky hit: least-loaded worker that currently holds (or is loading) this world;
                #    if every matching worker is saturated and room exists, spill onto an empty or fresh worker.
                matches = [s for s in self.slots.values() if world_key in s.keys()]
                if matches:
                    best = min(matches, key=lambda s: (max(s.draw_share, s.latency_share), s.open, s.slot_id))
                    if max(best.draw_share, best.latency_share) < WORKER_SPILL_SHARE:
                        slot = _use_existing(best)
                    elif idle_empty is not None:
                        slot = _use_existing(idle_empty)
                    elif self._can_spawn_locked(now):
                        slot = _spawn_new()
                    else:
                        slot = _use_existing(best)
                elif idle_empty is not None:
                    # 3. Clean idle worker with nothing currently loaded (e.g. fresh or post-eviction slot 0)
                    slot = _use_existing(idle_empty)
                elif self._can_spawn_locked(now):
                    # 4. Spawn a dedicated independent Filament worker when memory/ceiling allows
                    slot = _spawn_new()
                else:
                    # 5. Memory or worker limit reached: pack onto least-loaded worker
                    least = min(
                        self.slots.values(),
                        key=lambda s: (s.open, max(s.draw_share, s.latency_share), len(s.keys()), s.last_routed),
                    )
                    slot = _use_existing(least)

        if boot_slot is not None:
            self._boot_slot(boot_slot)
            if boot_slot.error is not None:
                with self.lock:
                    if self.slots.get(boot_slot.slot_id) is boot_slot:
                        del self.slots[boot_slot.slot_id]
                    now_fail = time.monotonic()
                    self._spawn_blocked_until = now_fail + WORKER_SPAWN_COOLDOWN_S
                    fallback = self._fallback_slot_locked(world_key, now_fail)
                self._terminate_slot(boot_slot)
                if fallback is not None:
                    self.say(f"renderer worker {boot_slot.slot_id} failed to start ({boot_slot.error}); "
                             f"falling back to worker {fallback.slot_id}")
                    return fallback
                raise RuntimeError(boot_slot.error)
            return boot_slot
        if wait_slot is not None:
            wait_slot.ready.wait(WORKER_START_S)
            if wait_slot.error is not None or not wait_slot.ready.is_set():
                err = wait_slot.error or f"renderer worker {wait_slot.slot_id} timed out starting"
                with self.lock:
                    fallback = self._fallback_slot_locked(world_key, time.monotonic())
                if fallback is not None:
                    self.say(f"renderer worker {wait_slot.slot_id} failed while waiting ({err}); "
                             f"falling back to worker {fallback.slot_id}")
                    return fallback
                raise RuntimeError(err)
        return slot

    def poll(self) -> None:
        """Refresh live worker snapshots, prune dead workers, and reap idle secondary workers."""
        now = time.monotonic()
        with self.lock:
            self._prune_dead_locked()
            snapshot = [s for s in self.slots.values() if s.ready.is_set() and s.alive()]
        any_busy = False
        reap: list[_WorkerSlot] = []
        for slot in snapshot:
            queried_at = time.monotonic()
            st = self._query_slot(slot)
            with self.lock:
                if self.slots.get(slot.slot_id) is not slot:
                    continue
                if st is None:
                    if not slot.alive():
                        del self.slots[slot.slot_id]
                        reap.append(slot)
                    continue
                self._apply_snapshot(slot, st, now, queried_at=queried_at)
                if slot.open > 0:
                    any_busy = True
                elif slot.slot_id > 0 and (now - slot.last_active) >= self.worker_idle_s:
                    del self.slots[slot.slot_id]
                    reap.append(slot)
        for slot in reap:
            self.say(f"reaping idle renderer worker {slot.slot_id} after {self.worker_idle_s:g} s")
            self._terminate_slot(slot)
        self._refresh_gpu()
        if any_busy:
            with self.lock:
                self.last = now

    def frame_share(self) -> float | None:
        """Combined live frame pressure: `max(max_worker_latency, max_worker_draw, live_gpu_util)`."""
        with self.lock:
            live = [s for s in self.slots.values() if s.ready.is_set() and s.alive()]
            latency = max((s.latency_share for s in live), default=0.0)
            drawing = max((s.draw_share for s in live), default=0.0)
            util = self._gpu_util
        if not (latency or drawing):
            return None
        gpu_share = (util / 100.0) if util is not None else 0.0
        return max(latency, drawing, gpu_share) or None

    def status(self) -> dict[str, Any]:
        """Read-only aggregated status across live workers (never reaps or mutates idle timers)."""
        with self.lock:
            live = [s for s in sorted(self.slots.values(), key=lambda x: x.slot_id) if s.ready.is_set() and s.alive()]
        scenes: list[dict[str, Any]] = []
        place_scenes: list[dict[str, Any]] = []
        workers = 0
        for slot in live:
            st = self._query_slot(slot)
            if st is None:
                continue
            workers += 1
            scenes.extend(st.get("scenes") or ())
            place_scenes.extend(st.get("place_scenes") or ())
        st_out: dict[str, Any] = {
            "device": self.device,
            "scenes": scenes,
            "place_scenes": place_scenes,
            "workers": workers,
            "max_workers": self.max_workers,
        }
        if self.filament_image:
            st_out["filament_image"] = self.filament_image
        return st_out

    def close_if_idle(self, idle_s: float) -> bool:
        """Poll workers and close the router once every worker has been idle for `idle_s`."""
        self.poll()
        with self.lock:
            if self.phase is not DoorPhase.LISTENING:
                return False
            if self.open or any(s.open > 0 for s in self.slots.values()):
                self.last = time.monotonic()
                return False
            if time.monotonic() - self.last < idle_s:
                return False
            self._to(DoorPhase.CLOSING)
        self.close()
        return True

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with self.lock:
                if self.phase is not DoorPhase.LISTENING:
                    conn.close()
                    return
                self.open += 1
            threading.Thread(target=self._serve, args=(conn,), daemon=True, name="router connection").start()

    def _serve(self, conn: socket.socket) -> None:
        try:
            header = _peek_header(conn, FIRST_S)
            op = header.get("op")
            if op == "status":
                pipe = wire.Pipe(conn)
                pipe.receive(FIRST_S)
                pipe.send({"status": self.status()})
                return
            if op in ("join", "join_place"):
                try:
                    slot = self._select_slot(_world_key(op, header))
                    self._handoff(slot, conn)
                except Exception as exc:  # noqa: BLE001
                    pipe = wire.Pipe(conn)
                    pipe.receive(FIRST_S)
                    pipe.send({"refused": f"{type(exc).__name__}: {exc}"})
                return
            pipe = wire.Pipe(conn)
            pipe.receive(FIRST_S)
            pipe.send({"refused": f"a connection opens with status, join, or join_place, not {op!r}"})
        except (wire.Closed, OSError, TimeoutError, ValueError, KeyError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            with self.lock:
                self.open -= 1
                self.last = time.monotonic()

    def close(self) -> None:
        """Stop listening and cleanly terminate every worker subprocess."""
        with self.lock:
            if self.phase is not DoorPhase.CLOSED:
                self._to(DoorPhase.CLOSED)
            slots = list(self.slots.values())
            self.slots.clear()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        self.path.unlink(missing_ok=True)
        for slot in slots:
            self._terminate_slot(slot)
