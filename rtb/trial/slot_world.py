"""Warm standing world server (`python -m rtb.trial.slot_world SOCKET`).

Runs inside a standing slot's persistent world container (`rtb/trial/slot.py`), keeping Python, MuJoCo, RTB imports,
and `rtb.mujoco.model_cache` hot across trials so consecutive episodes skip container creation, Python import startup,
and `MjSpec.compile()` while running every episode with a completely fresh `Episode`, `MjData`, `HostClient`, task
channel, and `/out` directory.

Protocol (Unix stream socket, one JSON object per line):
  -> {"op": "ping"}
  <- {"ok": true, "running": bool, "cache": {...}}
  -> {"op": "clean"}                                  # wipe /out, /run/rtb-box, /run/rtb (keeping /run/rtb/camera mount)
  <- {"ok": true}
  -> {"op": "start", "argv": [...], "env": {...}}     # launch one episode via rtb.trial.world._served
  <- {"ok": true}
  -> {"op": "status"}
  <- {"ok": true, "running": bool, "done": bool, "exit": int|null, "error": str|null}
  -> {"op": "stop", "timeout_s": 30.0}                # cleanly end linger/episode and join worker thread
  <- {"ok": true, "exit": int|null, "error": str|null}
  -> {"op": "shutdown"}                               # stop any episode and exit process 0
  <- {"ok": true}
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import sys
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path

# Eagerly import heavy modules ONCE at slot startup so per-trial starts pay zero import latency.
import mujoco  # noqa: F401

from ..core.case import load_case
from ..core.case_arg import CaseArg
from ..core.ending import telling
from ..hosts.realtime import AGENT_SET, CAMERA, ROOT, WORLD_OUT
from ..moves import no_move
from ..mujoco import model_cache
from . import world as W
from .trial import WORLD_BOX


def _wipe_dir(path: Path, *, keep: frozenset[str] = frozenset()) -> None:
    if not path.is_dir():
        return
    for entry in list(path.iterdir()):
        if entry.name in keep:
            if entry.is_symlink() or not entry.is_dir():
                raise RuntimeError(f"expected a mount directory at {entry}")
            _wipe_dir(entry)  # clear inside mount points (e.g. /run/rtb/camera) without removing the mount point
            continue
        # A stale ready mark, result or socket would be consumed by the next episode. Refuse a partial reset.
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink(missing_ok=True)


def _clean_slot_dirs() -> None:
    _wipe_dir(Path(WORLD_OUT))
    _wipe_dir(Path(WORLD_BOX))
    _wipe_dir(Path(ROOT), keep=frozenset({CAMERA}))


@dataclass(frozen=True)
class _SlotIdle:
    pass


@dataclass(frozen=True)
class _SlotRunning:
    thread: threading.Thread
    signals: W._Signals


@dataclass(frozen=True)
class _SlotStopping:
    thread: threading.Thread
    signals: W._Signals


@dataclass(frozen=True)
class _SlotDone:
    exit: int
    error: str | None = None


_SlotState = _SlotIdle | _SlotRunning | _SlotStopping | _SlotDone

_SLOT_NEXT: dict[type, frozenset[type]] = {
    _SlotIdle: frozenset({_SlotRunning}),
    _SlotRunning: frozenset({_SlotStopping, _SlotDone}),
    _SlotStopping: frozenset({_SlotDone}),
    _SlotDone: frozenset({_SlotIdle}),
}


class SlotWorld:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: _SlotState = _SlotIdle()

    def _to(self, state: _SlotState) -> None:
        if type(state) not in _SLOT_NEXT[type(self._state)]:
            raise no_move("SlotWorld", self._state, state)
        self._state = state

    def _snapshot_locked(self) -> dict:
        st = self._state
        if isinstance(st, _SlotIdle):
            return {"running": False, "done": False, "exit": None, "error": None}
        if isinstance(st, (_SlotRunning, _SlotStopping)):
            return {"running": True, "done": False, "exit": None, "error": None}
        return {"running": False, "done": True, "exit": st.exit, "error": st.error}

    def clean(self) -> dict:
        with self._lock:
            if isinstance(self._state, (_SlotRunning, _SlotStopping)):
                return {"ok": False, "error": "an episode is still running"}
            _clean_slot_dirs()
            if isinstance(self._state, _SlotDone):
                self._to(_SlotIdle())
        return {"ok": True}

    def start(self, argv: list[str], env: dict[str, str]) -> dict:
        with self._lock:
            if not isinstance(self._state, _SlotIdle):
                return {"ok": False, "error": "the slot must be idle and clean to start"}
            signals = W._Signals()
            thread = threading.Thread(target=self._run_episode, args=(list(argv), dict(env), signals),
                                      name="rtb-slot-episode", daemon=True)
            self._to(_SlotRunning(thread, signals))
            thread.start()
        return {"ok": True}

    def _run_episode(self, argv: list[str], env: dict[str, str], signals: W._Signals) -> None:
        saved = {k: os.environ.get(k) for k in env}
        try:
            for k, v in env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = str(v)
            a = W.parser().parse_args(argv)
            named = CaseArg.of(a.case)
            loaded = load_case(named.source)
            case = W._case(loaded, a, W.options(a.robot_opt))
            seed = case.seeds.dev[0] if a.seed is None else a.seed
            run_dir = Path(a.run_dir) if a.run_dir else Path(WORLD_OUT)
            with telling(run_dir) as told:
                result = W._served(case, seed, a, run_dir, told, signals)
            signals.to(W._Phase.OVER)
            done = _SlotDone(exit=int(W._judged(result)))
        except BaseException as exc:  # noqa: BLE001 (reported cleanly over slot socket)
            err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"
            done = _SlotDone(exit=2, error=err)
        finally:
            for k, old in saved.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old
        with self._lock:
            self._to(done)

    def status(self) -> dict:
        with self._lock:
            return {"ok": True, **self._snapshot_locked()}

    def stop(self, timeout_s: float = 30.0) -> dict:
        with self._lock:
            st = self._state
            if isinstance(st, _SlotRunning):
                thread, signals = st.thread, st.signals
                self._to(_SlotStopping(thread, signals))
            elif isinstance(st, _SlotStopping):
                thread, signals = st.thread, st.signals
            else:
                thread, signals = None, None
        if signals is not None:
            signals.request_stop()
            # If the episode is parked in realtime `hold()` waiting for AGENT_SET, release the hold so it exits cleanly.
            mark = Path(WORLD_OUT, AGENT_SET)
            if not mark.exists():
                try:
                    mark.write_text("stop\n", encoding="ascii")
                except OSError:
                    pass
        if thread is not None:
            thread.join(timeout=timeout_s)
        with self._lock:
            snap = self._snapshot_locked()
            return {"ok": not snap["running"], **snap}


def serve(socket_path: str) -> int:
    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    os.chmod(path, 0o666)
    server.listen(8)
    server.settimeout(0.5)

    world = SlotWorld()
    stop_flag = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_flag.set())
    signal.signal(signal.SIGINT, lambda *_: stop_flag.set())

    try:
        while not stop_flag.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(30.0)
                raw = b""
                try:
                    while not raw.endswith(b"\n"):
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        raw += chunk
                except (TimeoutError, OSError):
                    continue
                if not raw:
                    continue
                try:
                    req = json.loads(raw.decode("utf-8"))
                    op = req.get("op")
                    if op == "ping":
                        ans = {"ok": True, "running": world.status()["running"], "cache": model_cache.stats()}
                    elif op == "clean":
                        ans = world.clean()
                    elif op == "start":
                        ans = world.start(req["argv"], req.get("env") or {})
                    elif op == "status":
                        ans = world.status()
                    elif op == "stop":
                        ans = world.stop(float(req.get("timeout_s", 30.0)))
                    elif op == "shutdown":
                        world.stop(float(req.get("timeout_s", 30.0)))
                        ans = {"ok": True}
                        stop_flag.set()
                    else:
                        ans = {"ok": False, "error": f"unknown op {op!r}"}
                except Exception as exc:  # noqa: BLE001
                    ans = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                conn.sendall((json.dumps(ans) + "\n").encode("utf-8"))
    finally:
        world.stop(10.0)
        server.close()
        path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(serve(sys.argv[1]))
