"""Transport-agnostic HTTP/JSON fleet coordinator, `RunHttpBridge`, & concurrent worker (`rtb join http://...`).

Lets heterogeneous workers (ARM64 Linux hosts, x86-64 Linux hosts, Kubernetes Jobs, Slurm nodes, Modal
containers, SkyPilot VMs) join one benchmark run over plain HTTP/JSON with zero SSH assumptions:

1. **`RunHttpBridge`** (`rtb run bench.yaml --listen 0.0.0.0:8780 --token ...`):
   Exposes a live `rtb.bench.run.Run` directly over HTTP so remote HTTP workers share the EXACT same `Queue`,
   global `AdaptiveLimiter`, `HostHealth` quarantine, spend budget, and report writer as local & SSH workers:
   - `GET  /status`        — coordinator mode (`"run"`), queue counts, adaptive telemetry
   - `POST /fleet/join`    — register a matching checkout with a real-time executor and obtain the run plan
   - `POST /fleet/waiting` — renew leases, learn revocations/drain/stop, inspect waiting kinds
   - `POST /fleet/lease`   — lease trials subject to global adaptive concurrency & fair share
   - `POST /fleet/signal`  — push live mid-trial upstream signals (429/529/quota) to the global limiter
   - `POST /fleet/give`    — deliver trial result (and optional tar.gz record archive)
   - `POST /fleet/bye`     — cleanly leave the run

2. **`HttpFleetCoordinator`** (lightweight standalone work-stealing HTTP coordinator):
   - `POST /workers/register`  — register worker hostname, arch, CPU/GPU capacity
   - `POST /workers/heartbeat` — renew `leases` (trial ID to claim token), receive `yours`
   - `POST /workers/signal`    — report upstream 429/529/overload signals to global adaptive limiter
   - `POST /work/claim`        — lease the next ready trial and return its `lease` token
   - `POST /work/complete`     — submit the result with its `lease` (only the current attempt can commit)
   - `GET  /status`            — live queue, worker roster, completed counts, and adaptive state
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import platform
import socket
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace as dc_replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..core.adaptive import AdaptiveConfig, AdaptiveLimiter, backoff_delay
from ..core.provenance import tree_fingerprint
from ..exits import Refused

DEFAULT_LEASE_S = 300.0
DEFAULT_MAX_RETRIES = 3
HTTP_RETRY_ATTEMPTS = 4


class HttpFleetCoordinator:
    """Thread-safe HTTP/JSON work-stealing coordinator serving trial leases to remote `rtb join <url>` workers.

    Supports lease expiration + automatic requeue when a worker dies/is preempted, live worker heartbeats,
    retryable failure backoff, and optional global `AdaptiveLimiter` congestion control.
    """

    def __init__(
        self,
        trials: list[dict[str, Any]],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
        lease_s: float = DEFAULT_LEASE_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        adaptive_config: AdaptiveConfig | None = None,
    ):
        self._lock = threading.Lock()
        self._lease_s = max(0.05, float(lease_s))
        self._max_retries = max(1, int(max_retries))
        self._pending: list[dict[str, Any]] = [
            {"item": dict(t), "tries": 0, "ready_at": 0.0} for t in trials
        ]
        if len({str(slot["item"]["id"]) for slot in self._pending}) != len(self._pending):
            raise ValueError("standalone fleet trial IDs must be unique")
        self._in_flight: dict[str, dict[str, Any]] = {}
        self._results: dict[str, dict[str, Any]] = {}
        self._workers: dict[str, dict[str, Any]] = {}
        self._token = token
        self._done_evt = threading.Event()
        self._limiter = AdaptiveLimiter(
            "http-fleet",
            config=adaptive_config or AdaptiveConfig(
                unbounded=True, max_limit=max(64, len(self._pending)),
            ),
        )
        if not self._pending:
            self._done_evt.set()

        coord = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def _check_auth(self) -> bool:
                if not coord._token:
                    return True
                return self.headers.get("Authorization") == f"Bearer {coord._token}"

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b"{}"
                return json.loads(raw.decode("utf-8"))

            def do_GET(self):  # noqa: N802
                if not self._check_auth():
                    self._send(401, {"ok": False, "error": "unauthorized"})
                    return
                if self.path == "/status":
                    self._send(200, coord.status())
                    return
                self._send(404, {"ok": False, "error": "not found"})

            def do_POST(self):  # noqa: N802
                if not self._check_auth():
                    self._send(401, {"ok": False, "error": "unauthorized"})
                    return
                body = self._read_json()
                now = time.monotonic()
                if self.path == "/workers/register":
                    wname = str(body.get("name") or f"worker-{len(coord._workers)}")
                    with coord._lock:
                        coord._workers[wname] = {
                            "name": wname,
                            "arch": body.get("arch", "unknown"),
                            "cpus": int(body.get("cpus", 1)),
                            "joined_at": time.time(),
                            "last_seen": now,
                            "completed": coord._workers.get(wname, {}).get("completed", 0),
                        }
                    self._send(200, {"ok": True, "worker": wname, "lease_s": coord._lease_s})
                    return
                if self.path == "/workers/heartbeat":
                    wname = str(body.get("worker") or "unknown")
                    with coord._lock:
                        coord._reap_expired_locked(now)
                        if wname in coord._workers:
                            coord._workers[wname]["last_seen"] = now
                        # A restarted worker can have the same name as its predecessor.
                        # Only renew attempts the caller still has running.
                        leases = body.get("leases")
                        yours = []
                        for tid, entry in coord._in_flight.items():
                            if (entry["worker"] == wname and isinstance(leases, dict)
                                    and leases.get(tid) == entry["lease"]):
                                entry["expires_at"] = now + coord._lease_s
                                yours.append(tid)
                        done = not coord._pending and not coord._in_flight
                    self._send(200, {"ok": True, "yours": sorted(yours), "done": done})
                    return
                if self.path == "/workers/signal":
                    signals = body.get("signals") or []
                    with coord._lock:
                        in_flight = len(coord._in_flight)
                        if signals and coord._limiter.config.unbounded:
                            # Promote to active congestion control on the first upstream throttle signal
                            coord._limiter.config = dc_replace(coord._limiter.config, unbounded=False)
                        for sig in signals:
                            kind = str(sig.get("kind") or "")
                            ra = sig.get("retry_after_s")
                            ra_f = float(ra) if ra is not None else None
                            if kind == "turn_healthy":
                                coord._limiter.note_progress(in_flight, now)
                            elif sig.get("fatal") or kind in ("quota_exhausted", "auth_error"):
                                coord._limiter.note_fatal(now, reason=str(sig.get("detail") or kind), retry_after_s=ra_f)
                            elif kind in ("rate_limit", "overloaded", "transient_network"):
                                coord._limiter.note_congestion(in_flight, now, retry_after_s=ra_f, reason=kind)
                        _, _, wait_s = coord._limiter.can_acquire(in_flight, now)
                    self._send(200, {"ok": True, "wait_s": round(wait_s, 3) if math.isfinite(wait_s) else 0.0})
                    return
                if self.path == "/work/claim":
                    wname = str(body.get("worker") or "unknown")
                    with coord._lock:
                        coord._reap_expired_locked(now)
                        if wname in coord._workers:
                            coord._workers[wname]["last_seen"] = now
                        in_flight = len(coord._in_flight)
                        ok, _why, wait_s = coord._limiter.can_acquire(in_flight, now)
                        if ok and coord._pending:
                            ready_idx = next((i for i, e in enumerate(coord._pending) if e["ready_at"] <= now), None)
                            if ready_idx is not None:
                                slot = coord._pending.pop(ready_idx)
                                item = slot["item"]
                                tid = str(item["id"])
                                tries = slot["tries"] + 1
                                lease = os.urandom(16).hex()
                                coord._in_flight[tid] = {
                                    "lease": lease,
                                    "item": item,
                                    "worker": wname,
                                    "tries": tries,
                                    "claimed_at": time.time(),
                                    "expires_at": now + coord._lease_s,
                                }
                                coord._limiter.note_launch(now)
                                self._send(200, {"ok": True, "trial": item, "try": tries,
                                                 "lease": lease, "done": False})
                                return
                            soonest = min(e["ready_at"] - now for e in coord._pending)
                            self._send(200, {"ok": True, "trial": None, "done": False,
                                             "wait_s": round(max(0.05, soonest), 3)})
                            return
                        done = not coord._pending and not coord._in_flight
                        hint = 0.0 if done else (round(wait_s, 3) if math.isfinite(wait_s) and wait_s > 0 else 0.25)
                    self._send(200, {"ok": True, "trial": None, "done": done, "wait_s": hint})
                    return
                if self.path == "/work/complete":
                    tid = str(body["id"])
                    wname = str(body.get("worker") or "unknown")
                    result = dict(body.get("result") or {})
                    retryable = bool(body.get("retryable") or result.get("retryable"))
                    with coord._lock:
                        coord._reap_expired_locked(now)
                        flight = coord._in_flight.get(tid)
                        if not flight or flight["worker"] != wname or flight["lease"] != body.get("lease"):
                            # Revoked, expired or already committed. Leave any newer attempt intact.
                            self._send(200, {"ok": False, "error": "stale_lease"})
                            return
                        del coord._in_flight[tid]
                        if wname in coord._workers:
                            coord._workers[wname]["last_seen"] = now
                        if retryable and flight["tries"] < coord._max_retries:
                            delay = backoff_delay(flight["tries"], base_s=0.25, cap_s=10.0)
                            coord._pending.append({
                                "item": flight["item"],
                                "tries": flight["tries"],
                                "ready_at": now + delay,
                            })
                        else:
                            coord._results[tid] = {"id": tid, "worker": wname, "result": result}
                            if not retryable:
                                coord._limiter.note_success(len(coord._in_flight), now)
                            if wname in coord._workers:
                                coord._workers[wname]["completed"] += 1
                            if not coord._pending and not coord._in_flight:
                                coord._done_evt.set()
                    self._send(200, {"ok": True})
                    return
                self._send(404, {"ok": False, "error": "not found"})

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://{host}:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def _reap_expired_locked(self, now: float) -> list[str]:
        expired: list[str] = []
        for tid, entry in list(self._in_flight.items()):
            if now >= entry["expires_at"]:
                self._in_flight.pop(tid)
                expired.append(tid)
                if entry["tries"] < self._max_retries:
                    self._pending.append({
                        "item": entry["item"],
                        "tries": entry["tries"],
                        "ready_at": now,
                    })
                else:
                    self._results[tid] = {
                        "id": tid,
                        "worker": entry["worker"],
                        "result": {"success": False, "valid": False, "error": "lease_expired"},
                    }
        if not self._pending and not self._in_flight:
            self._done_evt.set()
        return expired

    def start(self) -> str:
        self._thread.start()
        return self.url

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._reap_expired_locked(time.monotonic())
            return {
                "mode": "fleet",
                "pending": len(self._pending),
                "in_flight": len(self._in_flight),
                "completed": len(self._results),
                "workers": dict(self._workers),
                "adaptive": self._limiter.snapshot(len(self._in_flight)),
            }

    def wait(self, timeout_s: float = 60.0) -> bool:
        # The last worker can disappear on its last try. No subsequent request
        # would then reap the lease or wake a caller waiting for completion.
        end = time.monotonic() + timeout_s
        while not self._done_evt.is_set():
            with self._lock:
                now = time.monotonic()
                self._reap_expired_locked(now)
                wake = min((job["expires_at"] for job in self._in_flight.values()), default=now + self._lease_s)
            if now >= end:
                break
            self._done_evt.wait(min(wake, end) - now)
        return self._done_evt.is_set()

    def results(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return dict(self._results)

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _safe_extract_tar(raw: bytes, dest: Path) -> None:
    """Safely extract a base64-transferred tar archive into `dest`, rejecting symlinks and path traversal."""
    dest.mkdir(parents=True)
    root = dest.resolve()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                continue
            target = (dest / rel).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is not None:
                target.write_bytes(src.read())


class RunHttpBridge:
    """HTTP/JSON bridge attached directly to a `rtb.bench.run.Run` (`rtb run --listen HOST:PORT`).

    Unifies SSH/Unix-socket workers and cloud/K8s/Slurm/LAN HTTP workers behind ONE `Queue`, ONE
    `AdaptiveLimiter`, ONE `HostHealth` table, and ONE spend budget.
    """

    def __init__(self, run, *, host: str = "0.0.0.0", port: int = 0, token: str | None = None):
        self.run = run
        self._token = token
        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def _check_auth(self) -> bool:
                if not bridge._token:
                    return True
                return self.headers.get("Authorization") == f"Bearer {bridge._token}"

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b"{}"
                return json.loads(raw.decode("utf-8"))

            def do_GET(self):  # noqa: N802
                if not self._check_auth():
                    self._send(401, {"ok": False, "error": "unauthorized"})
                    return
                if self.path == "/status":
                    r = bridge.run
                    with r.lock:
                        machines = {m: type(s).__name__.lower() for m, s in r.machines.items()}
                    self._send(200, {
                        "ok": True,
                        "mode": "run",
                        "run": r.id,
                        "over": r.over.is_set(),
                        "drained": r.drained,
                        "stopped": r.stopped,
                        "in_flight": r.queue.in_flight_count(),
                        "machines": machines,
                        "adaptive": r.bulkheads.snapshots({r._bulkhead: r.queue.in_flight_count()}),
                    })
                    return
                self._send(404, {"ok": False, "error": "not found"})

            def do_POST(self):  # noqa: N802
                if not self._check_auth():
                    self._send(401, {"ok": False, "error": "unauthorized"})
                    return
                from .run import Joined, Left, Silent

                body = self._read_json()
                r = bridge.run
                now = time.monotonic()

                if self.path == "/fleet/join":
                    name = str(body.get("machine") or body.get("name") or f"http-{len(r.machines)}")
                    tree = body.get("tree")
                    session = str(body.get("session") or "")
                    with r.lock:
                        existing = r.machines.get(name)
                        same_session = bool(session) and r._machine_sessions.get(name) == session
                        can_resume = same_session and existing is not None and not isinstance(existing, Left)
                        refused = (
                            "the run is over" if r.over.is_set() else
                            f"checkout mismatch ({tree} != {r.tree})" if tree != r.tree else
                            f"a machine named {name} has joined the run already"
                            if (name in r.machines and not can_resume) else None
                        )
                        if not refused:
                            if session:
                                r._machine_sessions[name] = session
                            if not can_resume:
                                r.machines[name] = Joined(now)
                                r.queue.join(name)
                            elif isinstance(existing, Silent):
                                r._machine_to(name, Joined(now))
                            r.heard[name] = now
                            r.dirty = True
                    if refused:
                        self._send(200, {"ok": False, "refused": refused})
                        return
                    r.say(f"{name} joined over HTTP")
                    self._send(200, {"ok": True, "machine": name, "plan": r.plan_for_machines(include_secrets=False)})
                    return

                name = str(body.get("machine") or body.get("worker") or "")
                if not name:
                    self._send(400, {"ok": False, "error": "missing machine name"})
                    return

                with r.lock:
                    st = r.machines.get(name)
                    if isinstance(st, Left):
                        self._send(200, {"ok": False, "refused": f"it left the run: {st.why}"})
                        return
                    if st is None:
                        self._send(200, {"ok": False, "refused": f"unknown machine {name}"})
                        return
                    r.heard[name] = now
                    if isinstance(st, Silent):
                        r._machine_to(name, Joined(now))
                r.queue.renew(name)

                if self.path == "/fleet/waiting":
                    ans = r._answer(name, {"say": "waiting", "running": body.get("running") or []})
                    self._send(200, {"ok": True, **ans})
                    return
                if self.path == "/fleet/lease":
                    ans = r._answer(name, {
                        "say": "lease",
                        "want": body.get("want") or {},
                        "never": body.get("never") or {},
                        "warm": body.get("warm") or [],
                    })
                    self._send(200, {"ok": True, **ans})
                    return
                if self.path == "/fleet/signal":
                    ans = r._answer(name, {"say": "signal", "signals": body.get("signals") or []})
                    self._send(200, {"ok": True, **ans})
                    return
                if self.path == "/fleet/give":
                    if body.get("run") and body.get("run") != r.id:
                        self._send(200, {"kept": False, "why": f"wrong run {body.get('run')}"})
                        return
                    trial_id = str(body["id"])
                    n = int(body.get("try", 1))
                    def receive(dest: Path) -> None:
                        _safe_extract_tar(base64.b64decode(body["tar_b64"], validate=True), dest)

                    try:
                        ans = r.ingest_give(name, trial_id, n, dict(body.get("record") or {}),
                                            receive=receive if body.get("tar_b64") else None)
                    except (tarfile.TarError, ValueError) as exc:
                        ans = {"kept": False, "why": f"invalid trial upload: {exc}"}
                    self._send(200, ans)
                    return
                if self.path == "/fleet/bye":
                    r._machine_to(name, Left("it said bye"))
                    self._send(200, {"ok": True, "bye": True})
                    return
                self._send(404, {"ok": False, "error": "not found"})

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self.port = int(self._httpd.server_address[1])
        display_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
        self.url = f"http://{display_host}:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="rtb-http-fleet", daemon=True)

    def start(self) -> str:
        self._thread.start()
        return self.url

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _http_request(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    method: str = "POST",
    token: str | None = None,
    timeout_s: float = 15.0,
    attempts: int = HTTP_RETRY_ATTEMPTS,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    last_exc: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if getattr(exc, "code", 0) not in (429, 502, 503, 504) or attempt >= attempts:
                raise
            time.sleep(backoff_delay(attempt, base_s=0.15, cap_s=3.0))
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt >= attempts:
                raise
            time.sleep(backoff_delay(attempt, base_s=0.15, cap_s=3.0))
    assert last_exc is not None
    raise last_exc


def _http_post(url: str, payload: dict[str, Any], *, token: str | None = None, timeout_s: float = 15.0) -> dict[str, Any]:
    return _http_request(url, payload, method="POST", token=token, timeout_s=timeout_s)


def _join_run_http(
    base: str,
    wname: str,
    warch: str,
    *,
    token: str | None = None,
    executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    concurrency: int = 1,
    poll_s: float = 0.2,
    tree: str | None = None,
) -> dict[str, Any]:
    """Drive a `RunHttpBridge` coordinator over HTTP/JSON with concurrent trial execution & live signal push."""
    if executor is None:
        raise Refused("a live HTTP run needs a real-time executor. Use `rtb run --on HOST` for a standard "
                      "worker, or supply a real-time executor to join_http_fleet().")
    session = f"{wname}-{os.getpid()}-{int(time.time() * 1000)}"
    joined = _http_post(
        f"{base}/fleet/join",
        {"machine": wname, "arch": warch, "session": session, "tree": tree or tree_fingerprint()},
        token=token,
    )
    if "refused" in joined:
        raise RuntimeError(f"run refused {wname}: {joined['refused']}")
    plan = joined["plan"]
    run_id = plan["id"]

    cap = max(1, int(concurrency))
    lock = threading.Lock()
    active: dict[str, tuple[dict[str, Any], Future]] = {}
    completed = 0
    done_evt = threading.Event()

    def _run_trial(leased: dict[str, Any]) -> None:
        nonlocal completed
        tid = str(leased["id"])
        try_n = int(leased.get("try", 1))
        try:
            try:
                rec = dict(executor(leased))
            except Exception as exc:  # noqa: BLE001
                rec = {
                    "valid": False,
                    "success": False,
                    "void": {"failure": "worker_error", "why": f"{type(exc).__name__}: {exc}"},
                    "problems": [str(exc)],
                    "notes": [],
                }
            rec.setdefault("machine_name", wname)
            if signals := rec.pop("_signals", None):
                try:
                    _http_post(f"{base}/fleet/signal", {"machine": wname, "signals": signals}, token=token)
                except Exception:  # noqa: BLE001
                    pass
            try:
                _http_post(
                    f"{base}/fleet/give",
                    {"machine": wname, "run": run_id, "id": tid, "try": try_n, "record": rec},
                    token=token,
                )
            except Exception:  # noqa: BLE001
                pass
        finally:
            with lock:
                active.pop(tid, None)
                completed += 1
            done_evt.set()

    with ThreadPoolExecutor(max_workers=cap, thread_name_prefix=f"rtb-http-{wname}") as pool:
        while True:
            done_evt.clear()
            with lock:
                running_ids = sorted(active)
                free = cap - len(active)
            ans = _http_post(f"{base}/fleet/waiting", {"machine": wname, "running": running_ids}, token=token)
            if "refused" in ans:
                break
            if ans.get("over") and not running_ids:
                break
            waiting = ans.get("waiting") or []
            wait_s = float(ans.get("wait_s") or 0.0)
            if free > 0 and waiting and not (ans.get("drain") or ans.get("stop")):
                want: dict[str, int] = {}
                remaining = free
                for item in waiting:
                    if remaining <= 0:
                        break
                    take = min(remaining, int(item.get("count", 1)))
                    want[item["kind"]] = take
                    remaining -= take
                if want:
                    leased_ans = _http_post(f"{base}/fleet/lease", {"machine": wname, "want": want}, token=token)
                    if leased_ans.get("wait_s"):
                        wait_s = max(wait_s, float(leased_ans["wait_s"]))
                    for item in leased_ans.get("leased") or ():
                        with lock:
                            active[str(item["id"])] = (item, pool.submit(_run_trial, item))
            sleep_s = min(poll_s, max(0.02, wait_s)) if wait_s > 0 else poll_s
            done_evt.wait(timeout=sleep_s)

    try:
        _http_request(f"{base}/fleet/bye", {"machine": wname}, token=token, attempts=1)
    except Exception:  # noqa: BLE001
        pass
    return {"worker": wname, "arch": warch, "completed": completed}


def join_http_fleet(
    coordinator_url: str,
    *,
    name: str | None = None,
    token: str | None = None,
    executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    arch: str | None = None,
    concurrency: int = 1,
    heartbeat_s: float = 5.0,
    tree: str | None = None,
) -> dict[str, Any]:
    """Connect this host as a fleet worker to `coordinator_url` and execute leased trials until drained.

    Automatically detects whether `coordinator_url` is a full `RunHttpBridge` (`rtb run --listen`) or a
    standalone `HttpFleetCoordinator`, runs up to `concurrency` trials in parallel, sends lease heartbeats,
    and retries transient HTTP transport errors with jittered backoff. A live run requires an explicit
    real-time executor reporting each player and the clock, as in `trial.play`. Only a standalone development
    fleet may default to step-locked evaluation.
    """
    base = coordinator_url.rstrip("/")
    wname = name or socket.gethostname()
    warch = arch or platform.machine()
    cap = max(1, int(concurrency))

    try:
        status = _http_request(f"{base}/status", method="GET", token=token, attempts=2)
    except Exception:  # noqa: BLE001
        status = {}
    if status.get("mode") == "run":
        return _join_run_http(base, wname, warch, token=token, executor=executor,
                              concurrency=cap, tree=tree)

    reg = _http_post(
        f"{base}/workers/register",
        {"name": wname, "arch": warch, "cpus": cap},
        token=token,
    )
    lease_s = float(reg.get("lease_s") or DEFAULT_LEASE_S)
    hb_interval = max(0.01, min(float(heartbeat_s), lease_s / 3.0))

    if executor is None:
        from ..core.runner import local_agent
        from ..trial.step_locked import run_step_locked

        def _default_exec(trial: dict[str, Any]) -> dict[str, Any]:
            # A standalone fleet can select an in-process agent, never a remote policy endpoint on this host.
            try:
                if trial.get("leaderboard_eligible") or any(
                    trial.get(k, "step_locked") != "step_locked" for k in ("clock", "clock_mode")
                ):
                    raise Refused("the standalone HTTP worker only supports step_locked trials")
                spec = trial.get("solver", "auto")
                if not isinstance(spec, str) or trial.get("players") or trial.get("policy_url"):
                    raise Refused("the standalone HTTP worker needs one local solver name")
                agent = local_agent(spec, house="auto")
            except Refused as exc:
                return {"valid": False, "success": False, "leaderboard_eligible": False, "error": str(exc)}
            # A roster constructs an agent per entity from the same validated solver selection.
            return run_step_locked(trial["case"], seed=int(trial.get("seed", 0)), robot=trial.get("robot"),
                                   agent=agent, solver=spec)

        executor = _default_exec

    stop_hb = threading.Event()
    lock = threading.Lock()
    active: dict[str, str | None] = {}
    completed = 0

    def _heartbeat_loop() -> None:
        while not stop_hb.wait(hb_interval):
            with lock:
                running = dict(active)
            if not running:
                continue
            try:
                _http_request(f"{base}/workers/heartbeat",
                              {"worker": wname, "running": sorted(running), "leases": running},
                              token=token, attempts=2)
            except (OSError, ValueError):
                pass

    hb_thread = threading.Thread(target=_heartbeat_loop, name=f"rtb-hb-{wname}", daemon=True)
    hb_thread.start()

    def _worker_loop() -> None:
        nonlocal completed
        while True:
            claimed = _http_post(f"{base}/work/claim", {"worker": wname}, token=token)
            trial = claimed.get("trial")
            if trial is None:
                if claimed.get("done", True):
                    return
                time.sleep(min(2.0, max(0.02, float(claimed.get("wait_s") or 0.1))))
                continue
            tid = str(trial["id"])
            lease = claimed.get("lease")  # older coordinators only check the worker name
            with lock:
                active[tid] = lease
            try:
                res = executor(trial)
                retryable = bool(isinstance(res, dict) and res.get("retryable"))
            except Exception as exc:  # noqa: BLE001
                res = {"valid": False, "success": False, "error": f"{type(exc).__name__}: {exc}", "retryable": True}
                retryable = True
            try:
                receipt = _http_post(
                    f"{base}/work/complete",
                    {"id": tid, "worker": wname, "lease": lease, "result": res, "retryable": retryable},
                    token=token,
                )
            finally:
                with lock:
                    if active.get(tid) == lease:
                        del active[tid]
            if receipt["ok"] and not retryable:
                with lock:
                    completed += 1

    try:
        if cap == 1:
            _worker_loop()
        else:
            with ThreadPoolExecutor(max_workers=cap, thread_name_prefix=f"rtb-fleet-{wname}") as pool:
                futs = [pool.submit(_worker_loop) for _ in range(cap)]
                for f in futs:
                    f.result()
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2.0)

    return {"worker": wname, "arch": warch, "completed": completed}
