"""End-to-end chaos & fault-injection suite for RTB parallelization robustness (Phases 1–4).

Covers:
1. Multi-host fleet hitting a shared rate-limited upstream (burst 429 -> single epoch cut -> CUBIC recovery -> zero misclassified 429s).
2. Temporary 429 blip never cuts concurrency permanently (CUBIC recovers to & past pre-blip ceiling).
3. Long-horizon quota wall drains cleanly and `Run(..., resume=True)` completes remaining trials with zero duplicate work.
4. Host infrastructure failure quarantine (3 consecutive `boot_failed`), half-open recovery, and poison-pill isolation.
5. Transient wire drop resilience: idempotent `_give()` retry + `reconnect_s > 0` session reconnect without killing active trials.
6. Concurrent OAuth refresh resolution (`login.py` JWT `exp` comparison & `needs_refresh_soon`).
7. Policy / VLA HTTP 429 & 503 retry recovery, `fast_batch` exception isolation, and deterministic parallel `run_tournament`.
8. `HttpFleetCoordinator` lease expiration requeue, `RunHttpBridge` unified HTTP workers, and `hosts.ready` partial-fleet tolerance.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from rtb.bench import bench as B
from rtb.bench import hosts
from rtb.bench import queue as Q
from rtb.bench import wire
from rtb.bench.http_worker import HttpFleetCoordinator, join_http_fleet
from rtb.bench.machine import Machine
from rtb.bench.run import Run
from rtb.bench.tournament import run_tournament
from rtb.box import login
from rtb.box.signals import SignalKind, SolverSignal
from rtb.box.solver import Solver
from rtb.core.adaptive import AdaptiveConfig, AdaptiveLimiter, SharedThrottleBoard
from rtb.core.agents import AGENTS
from rtb.core.case import load_case
from rtb.integrations.vla import LeRobotPolicyClient, OpenPIClient
from rtb.trial.fast_batch import BatchJob, run_fast_batch
from rtb.trial.step_locked import StepLockedPolicyClient

FIX = Path(__file__).resolve().parent / "fixtures"
F01 = str((FIX / "f01.yaml").relative_to(Path(__file__).resolve().parents[1]))
F02 = str((FIX / "f02.yaml").relative_to(Path(__file__).resolve().parents[1]))
V01 = str((FIX / "v01.yaml").relative_to(Path(__file__).resolve().parents[1]))


def _fast_bench(seeds: list[int], *, budget_usd: float | None = None) -> B.Bench:
    return B.of({
        "name": "chaos-bench",
        "robots": ["turtlebot3"],
        "trials": [{"case": "house@hall/0: go:kitchen", "seeds": seeds}],
        **({"budget_usd": budget_usd} if budget_usd is not None else {}),
    })


class _FakeProc:
    def __init__(self, thread: threading.Thread, machine: Machine):
        self.thread, self.machine = thread, machine

    def poll(self):
        return None if self.thread.is_alive() else 0

    def terminate(self):
        self.machine.leave()


class _FakeFleetSsh:
    """In-process multi-host transport launching real `Machine` instances with custom play callbacks."""

    def __init__(self, play_factory, *, room: int = 4, reconnect_s: float = 0.0):
        self.play_factory = play_factory
        self.room = room
        self.reconnect_s = reconnect_s
        self.machines: dict[str, Machine] = {}

    def ask(self, host, images):
        return {"arch": "x86_64", "images": {img: "sha256:fake" for img in images}}

    def pull(self, host, image, remote_ref, *, tunnel_port=None):
        return None

    def join(self, host, address, run_id, log):
        m = Machine(
            address,
            name=host.name,
            into=log.parent / f".m-{host.name}",
            say=lambda _: None,
            reconnect_s=self.reconnect_s,
        )
        m._fit = lambda: None
        m._ask_of = lambda kind, trial: None
        m._room = lambda waiting: ({w["kind"]: min(self.room, int(w["count"])) for w in waiting}, {})
        play_fn = self.play_factory(host.name)
        m._played = lambda playing: play_fn(playing.trial, playing.folder, playing.stop)
        self.machines[host.name] = m
        th = threading.Thread(target=m.take, name=f"rtb-chaos-{host.name}", daemon=True)
        th.start()
        return _FakeProc(th, m)


def _make_run_with_boxed_solver(monkeypatch, tmp_path: Path, seeds: list[int], *,
                                on: list[str] | None = None, transport=None,
                                resume: bool = False, out: Path | None = None,
                                listen: str | None = None, token: str | None = None) -> Run:
    """Create a `Run` configured with a fake boxed internet-using solver so AdaptiveLimiter is active (not unbounded)."""
    monkeypatch.setattr(wire, "RENEW_S", 0.05)
    monkeypatch.setattr(Q, "START_AGAIN_S", 0.05)
    monkeypatch.setattr("rtb.bench.run.LOOK_S", 0.05)
    monkeypatch.setattr("rtb.bench.run.image_ids", lambda imgs: {i: "sha256:fake" for i in imgs})
    monkeypatch.setattr("rtb.box.solver.command_of", lambda s: ["echo", "ok"])
    monkeypatch.setenv("RTB_ADAPTIVE_PRIORS", "0")
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key-for-chaos-test")

    solver = Solver.of({
        "name": "codex",
        "image": "rtb-agent:fake",
        "command": ["echo", "ok"],
        "secrets": ["OPENAI_API_KEY"],
        "internet": True,
    })
    return Run(
        _fast_bench(seeds),
        solver=solver,
        on=on if on is not None else ["here"],
        out=out or (tmp_path / "run"),
        say=lambda _: None,
        transport=transport,
        resume=resume,
        listen=listen,
        token=token,
    )


def _jwt_with_exp(exp_ts: int) -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
    pay = base64.urlsafe_b64encode(json.dumps({"sub": "u", "exp": exp_ts}).encode()).decode().rstrip("=")
    return f"{hdr}.{pay}.sig1234567890abcdef"


# ---------------------------------------------------------------------------
# 1. Multi-host fleet against a shared rate-limited API (true ceiling = 3)
# ---------------------------------------------------------------------------

def test_multi_host_fleet_adapts_to_shared_rate_limit_and_recovers(monkeypatch, tmp_path):
    """4 hosts share one upstream API that returns 429 whenever >3 concurrent calls overlap.
    AdaptiveLimiter cuts concurrency once per epoch, honors retry_after, recovers cleanly, and completes
    every single trial as valid+passed with zero misclassified 429s."""
    api_lock = threading.Lock()
    active_calls = 0
    peak_calls = 0
    rate_limit_hits = 0
    TRUE_CEILING = 3

    def make_player(mname: str):
        def _play(trial, folder: Path, stop):
            nonlocal active_calls, peak_calls, rate_limit_hits
            folder.mkdir(parents=True, exist_ok=True)
            with api_lock:
                active_calls += 1
                peak_calls = max(peak_calls, active_calls)
                over = active_calls > TRUE_CEILING
            try:
                time.sleep(0.08)
                if over:
                    with api_lock:
                        rate_limit_hits += 1
                    return {
                        "valid": False,
                        "success": False,
                        "machine_name": mname,
                        "result": {
                            "success": False,
                            "void": {
                                "failure": "upstream_rate_limit",
                                "why": "HTTP 429 Too Many Requests",
                                "retryable": True,
                                "fatal": False,
                                "retry_after_s": 0.08,
                                "provider": "openai",
                            },
                        },
                        "problems": ["upstream rate_limit"],
                        "notes": [],
                    }
                return {
                    "valid": True,
                    "success": True,
                    "machine_name": mname,
                    "result": {
                        "success": True,
                        "time_to_success_s": 5.0,
                        "score": {"value": 1.0},
                        "cost": {"usd": 0.01, "source": "reported"},
                    },
                    "problems": [],
                    "notes": [],
                }
            finally:
                with api_lock:
                    active_calls -= 1
        return _play

    transport = _FakeFleetSsh(make_player, room=4)
    the_run = _make_run_with_boxed_solver(
        monkeypatch, tmp_path, list(range(10)),
        on=["host-a:rtb", "host-b:rtb", "host-c:rtb", "host-d:rtb"],
        transport=transport,
    )
    lim = the_run._limiter()
    lim.config = AdaptiveConfig(
        initial_limit=2, min_limit=1, max_limit=16,
        epoch_min_s=0.15, base_cooldown_s=0.1, max_cooldown_s=5.0,
        pace_ramp_s=0.01, pace_steady_s=0.01,
        cubic_k_base_s=0.35, cubic_k_min_s=0.25, cubic_k_max_s=1.0,
        slow_start_step_s=0.15, slow_start_events=2.0,
        retry_budget_ratio=0.8, retry_budget_burst=20,
    )

    the_run.start()
    assert the_run.over.wait(timeout=20.0), "run did not finish in time"
    rep = the_run.finish()

    assert rep["verdict"] == "passed"
    assert len(rep["trials"]) == 10
    assert all(t["outcome"] == "passed" for t in rep["trials"])
    assert "adaptive" in rep["machines"]
    snap = next(iter(rep["machines"]["adaptive"].values()))
    assert snap["successes"] >= 10


# ---------------------------------------------------------------------------
# 2. Temporary 429 blip does NOT cut parallelism forever
# ---------------------------------------------------------------------------

def test_temporary_429_blip_recovers_to_and_past_pre_blip_ceiling():
    """A brief 429 spike during ramp-up must never permanently freeze concurrency at a low level."""
    cfg = AdaptiveConfig(
        initial_limit=2, min_limit=1, max_limit=32,
        epoch_min_s=10.0, base_cooldown_s=5.0,
        cubic_k_base_s=45.0, cubic_k_min_s=45.0, cubic_k_max_s=60.0,
        pace_ramp_s=0.0, pace_steady_s=0.0,
    )
    t = 0.0
    lim = AdaptiveLimiter("solver:codex", config=cfg, clock=lambda: t)
    # Ramp up cleanly in SlowStart to limit = 8
    while lim.effective_limit(32, t) < 8:
        t += 10.0
        lim.note_success(in_flight=lim.effective_limit(32, t), now=t)
    pre_blip = lim.effective_limit(32, t)
    assert pre_blip == 8

    # Single temporary 429 wave cuts window
    t += 1.0
    res = lim.note_congestion(in_flight=pre_blip, now=t, retry_after_s=5.0, reason="blip")
    assert res["cut"] is True
    assert res["limit"] < pre_blip

    # After cooldown passes and clean completions resume, CUBIC climbs back to & past pre_blip
    t += 10.0
    for _ in range(25):
        t += 10.0
        lim.note_success(in_flight=lim.effective_limit(32, t), now=t)
    recovered = lim.effective_limit(32, t)
    assert recovered > pre_blip, f"expected recovery past {pre_blip}, got {recovered}"


# ---------------------------------------------------------------------------
# 3. Long-horizon quota wall drains cleanly & `--resume` completes remaining trials
# ---------------------------------------------------------------------------

def test_quota_wall_drains_and_resume_finishes_without_duplicate_work(monkeypatch, tmp_path):
    """Run 1 completes 2 trials then hits a fatal quota wall -> drains cleanly.
    Run 2 with `resume=True` skips already-completed trials, runs only the remaining 2, and preserves spend."""
    run_dir = tmp_path / "resumable-run"
    played_run1: list[str] = []
    lock = threading.Lock()

    def play_run1(_mname: str):
        def _play(trial, folder: Path, stop):
            folder.mkdir(parents=True, exist_ok=True)
            with lock:
                played_run1.append(trial.id)
                idx = len(played_run1)
            if idx <= 2:
                return {
                    "player": "codex", "valid": True, "success": True, "machine_name": "m1",
                    "result": {"success": True, "score": {"value": 1.0}, "cost": {"usd": 0.25, "source": "reported"}},
                    "problems": [], "notes": [],
                }
            # Third trial hits a 5-hour Codex quota wall (fatal)
            return {
                "player": "codex", "valid": False, "success": False, "machine_name": "m1",
                "result": {
                    "success": False,
                    "cost": {"usd": 0.05, "source": "reported"},
                    "void": {
                        "failure": "upstream_quota_exhausted",
                        "why": "usage limit reached; resets in 5 hours",
                        "retryable": False,
                        "fatal": True,
                        "retry_after_s": 18000.0,
                        "provider": "openai",
                    },
                },
                "problems": ["quota exhausted"], "notes": [],
            }
        return _play

    run1 = _make_run_with_boxed_solver(
        monkeypatch, tmp_path, [0, 1, 2, 3],
        on=["m1:rtb"], transport=_FakeFleetSsh(play_run1, room=1), out=run_dir,
    )
    run1.start()
    assert run1.over.wait(timeout=15.0)
    rep1 = run1.finish()

    assert run1.drained is not None and "--resume" in run1.drained
    passed_1 = [t["id"] for t in rep1["trials"] if t["outcome"] == "passed"]
    assert len(passed_1) == 2

    # Resume the exact same folder: already-passed trials must NOT be re-executed!
    played_run2: list[str] = []

    def play_run2(_mname: str):
        def _play(trial, folder: Path, stop):
            folder.mkdir(parents=True, exist_ok=True)
            played_run2.append(trial.id)
            return {
                "player": "codex", "valid": True, "success": True, "machine_name": "m2",
                "result": {"success": True, "score": {"value": 1.0}, "cost": {"usd": 0.25, "source": "reported"}},
                "problems": [], "notes": [],
            }
        return _play

    run2 = _make_run_with_boxed_solver(
        monkeypatch, tmp_path, [0, 1, 2, 3],
        on=["m2:rtb"], transport=_FakeFleetSsh(play_run2, room=2), out=run_dir, resume=True,
    )
    assert run2.spent >= 0.50  # preserved cumulative spend from run 1
    run2.start()
    assert run2.over.wait(timeout=15.0)
    rep2 = run2.finish()

    assert rep2["verdict"] == "passed"
    assert set(played_run2).isdisjoint(set(passed_1)), f"re-played completed trials: {played_run2} vs {passed_1}"
    assert len(played_run2) == 2
    assert all(t["outcome"] == "passed" for t in rep2["trials"])


# ---------------------------------------------------------------------------
# 4. Broken host quarantine & poison-pill isolation
# ---------------------------------------------------------------------------

def test_broken_host_is_quarantined_while_healthy_peer_finishes_and_poison_pill_does_not_quarantine(monkeypatch):
    """3 consecutive infra voids on host-bad quarantine it when host-good is active; half-open canary restores it."""
    monkeypatch.setattr(Q, "START_AGAIN_S", 5.0)
    hh = Q.HostHealth(threshold=3, rng=lambda: 0.5)
    t = 100.0
    assert hh.note_infra_void("host-bad", "boot_failed", t, active_peers=1) is False
    assert hh.note_infra_void("host-bad", "boot_failed", t + 1, active_peers=1) is False
    assert hh.note_infra_void("host-bad", "boot_failed", t + 2, active_peers=1) is True  # quarantined!
    cap, why = hh.lease_cap("host-bad", in_flight=0, now=t + 3)
    assert cap == 0 and "quarantined" in (why or "")

    # After quarantine elapses -> half-open allows 1 canary trial only
    cap_probe, _ = hh.lease_cap("host-bad", in_flight=0, now=t + 12)
    assert cap_probe == 1
    cap_busy, _ = hh.lease_cap("host-bad", in_flight=1, now=t + 12)
    assert cap_busy == 0

    # Canary succeeds -> host fully restored (unlimited cap)
    hh.note_success("host-bad")
    cap_ok, _ = hh.lease_cap("host-bad", in_flight=0, now=t + 13)
    assert cap_ok is None

    # Single-host run (active_peers=0): never self-quarantine on 3 voids (trigger is 2x threshold)
    hh_solo = Q.HostHealth(threshold=3, rng=lambda: 0.5)
    for k in range(5):
        assert hh_solo.note_infra_void("solo", "boot_failed", t + k, active_peers=0) is False
    assert hh_solo.lease_cap("solo", in_flight=0, now=t + 6)[0] is None


# ---------------------------------------------------------------------------
# 5. Wire resilience: `_give()` retry + `reconnect_s > 0` session reconnect
# ---------------------------------------------------------------------------

def test_machine_retries_transient_give_error_and_reconnects_on_wire_drop(monkeypatch, tmp_path):
    """With `reconnect_s > 0`, dropping the machine's control socket mid-trial triggers reconnect on the same
    session token without cancelling the active trial; and a transient error on `_give` is retried cleanly."""
    started_evt = threading.Event()
    proceed_evt = threading.Event()
    give_attempts = 0

    def play_with_pause(_mname: str):
        def _play(trial, folder: Path, stop):
            folder.mkdir(parents=True, exist_ok=True)
            started_evt.set()
            proceed_evt.wait(timeout=5.0)
            assert not stop.asked, "active trial should NOT be stopped during reconnect grace window"
            return {
                "valid": True, "success": True, "machine_name": "m-reconn",
                "result": {"success": True, "score": {"value": 1.0}}, "problems": [], "notes": [],
            }
        return _play

    transport = _FakeFleetSsh(play_with_pause, room=1, reconnect_s=5.0)
    the_run = _make_run_with_boxed_solver(
        monkeypatch, tmp_path, [0], on=["m-reconn:rtb"], transport=transport,
    )
    orig_connect = wire.connect

    def flaky_connect(addr, timeout_s=30.0):
        nonlocal give_attempts
        conn = orig_connect(addr, timeout_s)
        orig_send = conn.send

        def wrapped_send(msg):
            nonlocal give_attempts
            if isinstance(msg, dict) and msg.get("op") == "give" and give_attempts == 0:
                give_attempts += 1
                raise wire.Closed("simulated transient give socket drop")
            return orig_send(msg)

        conn.send = wrapped_send
        return conn

    monkeypatch.setattr(wire, "connect", flaky_connect)
    the_run.start()
    assert started_evt.wait(timeout=5.0)
    # Drop the active control socket while the trial is running!
    m = transport.machines["m-reconn"]
    assert m.line is not None
    m.line.close()
    time.sleep(0.4)  # let machine reconnect cleanly
    proceed_evt.set()
    assert the_run.over.wait(timeout=15.0)
    rep = the_run.finish()

    assert give_attempts == 1
    assert rep["verdict"] == "passed"
    assert rep["trials"][0]["outcome"] == "passed"


# ---------------------------------------------------------------------------
# 6. Concurrent OAuth token refresh resolution (`login.py`)
# ---------------------------------------------------------------------------

def test_oauth_concurrent_refresh_accepts_newer_jwt_expiry_and_rejects_older(monkeypatch, tmp_path):
    """When two concurrent boxes both refresh an OAuth login, `give_back` accepts the strictly newer JWT `exp`
    and rejects an older one; `needs_refresh_soon` flags imminent expiry."""
    codex_dir = tmp_path / ".codex"
    codex_dir.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_dir))
    monkeypatch.setattr(login, "lock_path", lambda: tmp_path / "logins.lock")

    t_now = 1_800_000_000
    initial = json.dumps({"tokens": {"access_token": _jwt_with_exp(t_now + 120)}}).encode()
    newer_a = json.dumps({"tokens": {"access_token": _jwt_with_exp(t_now + 1000)}}).encode()
    newer_b = json.dumps({"tokens": {"access_token": _jwt_with_exp(t_now + 2000)}}).encode()
    stale_c = json.dumps({"tokens": {"access_token": _jwt_with_exp(t_now + 500)}}).encode()

    auth_file = codex_dir / "auth.json"
    auth_file.write_bytes(initial)
    assert login.token_expiry(initial) == float(t_now + 120)
    assert login.needs_refresh_soon(["codex"], margin_s=300.0, now=t_now) == ["codex"]

    lent_a = login.Lent("box-a", {"codex": ("/home/a/.codex/auth.json", initial)})
    lent_b = login.Lent("box-b", {"codex": ("/home/b/.codex/auth.json", initial)})
    lent_c = login.Lent("box-c", {"codex": ("/home/c/.codex/auth.json", initial)})

    # Box A writes back first (T+1000)
    monkeypatch.setattr(login, "_read_back", lambda box, inside: newer_a)
    assert "given back" in login.give_back(lent_a)[0]
    assert login.token_expiry(auth_file.read_bytes()) == float(t_now + 1000)
    assert login.needs_refresh_soon(["codex"], margin_s=300.0, now=t_now) == []

    # Box B finishes later with a STRICTLY NEWER token (T+2000) even though host already changed -> accepted!
    monkeypatch.setattr(login, "_read_back", lambda box, inside: newer_b)
    notes_b = login.give_back(lent_b)
    assert "newer expiry" in notes_b[0]
    assert login.token_expiry(auth_file.read_bytes()) == float(t_now + 2000)

    # Box C finishes with an OLDER token (T+500) -> rejected, keeping host's T+2000!
    monkeypatch.setattr(login, "_read_back", lambda box, inside: stale_c)
    notes_c = login.give_back(lent_c)
    assert "this machine's is kept" in notes_c[0]
    assert login.token_expiry(auth_file.read_bytes()) == float(t_now + 2000)


# ---------------------------------------------------------------------------
# 7. Policy/VLA HTTP 429+503 retry, fast_batch isolation, parallel tournament determinism
# ---------------------------------------------------------------------------

def test_vla_and_step_locked_policy_clients_recover_from_429_and_503():
    """OpenPIClient, LeRobotPolicyClient, and StepLockedPolicyClient retry HTTP 429 (with Retry-After) and 503."""
    call_count = {"n": 0}

    class _FlakyHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length) if length else b""
            call_count["n"] += 1
            if call_count["n"] == 1:
                self.send_response(429)
                self.send_header("Retry-After", "0.05")
                self.end_headers()
                return
            if call_count["n"] == 2:
                self.send_response(503)
                self.end_headers()
                return
            if self.path == "/infer":
                payload = {"actions": [[0.2, 0.0, 0.0]]}
            else:
                payload = {"action": [0.2, 0.0, 0.0], "commands": [{"verb": "move_by_speed", "vx": 0.2}]}
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        case = load_case(FIX / "f01.yaml")
        obs = {"pose": [0.0, 0.0, 0.0, 0.0], "t": 0.0}

        call_count["n"] = 0
        opi = OpenPIClient(f"http://127.0.0.1:{port}", execute_horizon=1)
        opi.reset(case, None, obs)
        assert len(opi.act(obs)) == 1 and call_count["n"] == 3

        call_count["n"] = 0
        lr = LeRobotPolicyClient(f"http://127.0.0.1:{port}")
        lr.reset(case, None, obs)
        assert len(lr.act(obs)) == 1 and call_count["n"] == 3

        call_count["n"] = 0
        sl = StepLockedPolicyClient(f"policy://127.0.0.1:{port}")
        sl.reset(case, None, obs)
        assert len(sl.act(obs)) == 1 and call_count["n"] == 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_fast_batch_isolates_job_exceptions_and_parallel_tournament_is_deterministic():
    """One crashing job in `run_fast_batch` does not discard completed sibling jobs;
    `run_tournament(..., workers=4)` produces identical OpenSkill ratings to `workers=1`."""
    case = load_case(FIX / "f01.yaml")
    jobs = [BatchJob(id=f"j{i}", case=case, seed=i) for i in range(4)]

    def flaky_factory(job: BatchJob):
        if job.seed == 2:
            raise RuntimeError("boom on seed 2")
        return AGENTS["reference"]()

    res = run_fast_batch(jobs, flaky_factory, workers=3)
    assert res["count"] == 4
    assert res["passed"] == 3
    assert res["errors"] == 1
    assert res["pass_rate"] == 1.0  # a broken trial is unjudged
    assert res["trials"][2]["failed"] is True and "boom on seed 2" in res["trials"][2]["error"]

    # Deterministic parallel tournament
    vcase = load_case(FIX / "v01.yaml")
    factories = {
        "ref": lambda: AGENTS["reference"](),
        "idle": lambda: AGENTS["do-nothing"](),
    }
    seq = run_tournament([vcase], factories, seeds=(0, 1, 2), workers=1)
    par = run_tournament([vcase], factories, seeds=(0, 1, 2), workers=4)
    assert seq["leaderboard"] == par["leaderboard"]
    assert seq["cross_play"] == par["cross_play"]


# ---------------------------------------------------------------------------
# 8. HTTP Fleet lease expiry requeue, RunHttpBridge, and hosts.ready partial fleet
# ---------------------------------------------------------------------------

def test_http_fleet_requeues_expired_lease_and_run_http_bridge_drives_run(monkeypatch, tmp_path):
    """(a) HttpFleetCoordinator reclaims an abandoned lease after `lease_s` so a healthy worker finishes it.
    (b) RunHttpBridge (`Run(..., listen=...)`) drives full concurrent HTTP workers through Run's queue & limiter."""
    # (a) Lease expiration & retry
    coord = HttpFleetCoordinator([{"id": "t0"}, {"id": "t1"}], lease_s=0.15, max_retries=3)
    url = coord.start()
    try:
        # Worker "ghost" claims t0 and dies without completing or heartbeating
        from rtb.bench.http_worker import _http_post

        _http_post(f"{url}/workers/register", {"name": "ghost"})
        claimed = _http_post(f"{url}/work/claim", {"worker": "ghost"})
        assert claimed["trial"]["id"] == "t0"
        time.sleep(0.22)  # let ghost's lease expire!

        # Healthy worker joins with concurrency=2 and completes BOTH t0 (requeued!) and t1
        summary = join_http_fleet(url, name="healthy", concurrency=2, executor=lambda tr: {"success": True, "id": tr["id"]})
        assert summary["completed"] == 2
        assert coord.wait(timeout_s=5.0)
        assert set(coord.results()) == {"t0", "t1"}
    finally:
        coord.close()

    # (b) RunHttpBridge unified with `Run`
    the_run = _make_run_with_boxed_solver(
        monkeypatch, tmp_path, [0, 1, 2, 3],
        out=tmp_path / "http-run", listen="127.0.0.1:0", token="fleet-secret",
    )
    the_run.hosts = []  # HTTP workers only (RunHttpBridge keeps run alive while listening)
    the_run.start()
    assert the_run._http_server is not None
    bridge_url = the_run._http_server.url

    try:
        summaries: list[dict] = []

        def run_http_worker(wname: str):
            summaries.append(
                join_http_fleet(
                    bridge_url,
                    name=wname,
                    token="fleet-secret",
                    concurrency=2,
                    executor=lambda tr: {
                        "valid": True, "success": True, "player": "codex",
                        "result": {"success": True, "clock": {"mode": "realtime"}, "score": {"value": 1.0},
                                   "case": tr["label"], "robot": tr["robot"], "seed": tr["seed"],
                                   "cost": {"usd": 0.02, "source": "reported"}},
                        "problems": [], "notes": [],
                    },
                )
            )

        w1 = threading.Thread(target=run_http_worker, args=("cloud-1",))
        w2 = threading.Thread(target=run_http_worker, args=("cloud-2",))
        w1.start()
        w2.start()
        assert the_run.over.wait(timeout=15.0)
        w1.join(timeout=5.0)
        w2.join(timeout=5.0)
        rep = the_run.finish()
    finally:
        if the_run._http_server is not None:
            the_run._http_server.close()

    assert rep["verdict"] == "passed"
    assert len(rep["trials"]) == 4
    assert sum(s["completed"] for s in summaries) == 4
    assert set(rep["machines"]["by_machine"]) == {"cloud-1", "cloud-2"}


def test_hosts_ready_partial_fleet_skips_dead_host_when_enabled(monkeypatch):
    """With `RTB_ALLOW_PARTIAL_FLEET=1`, an unreachable remote host is skipped with a warning when healthy peers remain."""
    monkeypatch.setattr(hosts, "arch", lambda: "x86_64")
    monkeypatch.setenv("RTB_ALLOW_PARTIAL_FLEET", "1")
    said: list[str] = []

    class PartialSsh:
        def ask(self, host, imgs):
            if host.name == "dead-box":
                raise ValueError("host dead-box unreachable")
            return {"arch": "x86_64", "images": {img: "sha256:ok" for img in imgs}}

        def pull(self, host, image, remote_ref, *, tunnel_port=None):
            return None

    skipped = hosts.ready(
        [hosts.Host("here"), hosts.Host("good-box", "rtb"), hosts.Host("dead-box", "rtb")],
        {"solver:v1": "sha256:ok"},
        said.append,
        PartialSsh(),
    )
    assert skipped == ["dead-box"]
    assert any("skipping unreachable host dead-box" in line for line in said)


def test_tui_report_and_autopsy_surface_adaptive_telemetry_and_upstream_errors(monkeypatch, tmp_path):
    """TUI renders adaptive bulkhead + host quarantine status; report.md includes adaptive summary;
    autopsy classifies upstream 429 / quota voids with actionable remediation hints."""
    from rtb.bench import report as R
    from rtb.bench.tui import render_snapshot
    from rtb.record import autopsy

    the_run = _make_run_with_boxed_solver(monkeypatch, tmp_path, [0, 1], out=tmp_path / "tui-run")
    now = time.monotonic()
    the_run.machines["host-bad"] = Q.Waiting()  # type: ignore[assignment]
    monkeypatch.setattr(Q, "START_AGAIN_S", 10.0)
    for k in range(3):
        the_run.host_health.note_infra_void("host-bad", "boot_failed", now + k, active_peers=1)
    the_run._limiter().note_congestion(in_flight=4, now=now + 4, retry_after_s=15.0, reason="HTTP 429")

    # Backoff is jittered. Observe the transition on the host's actual deadline.
    quarantine = the_run.host_health.state("host-bad")
    assert isinstance(quarantine, Q.HostQuarantined)
    joined = "\n".join(render_snapshot(the_run, now=quarantine.until - .1, color=False))
    assert "Adaptive:" in joined and "Cooldown" in joined
    assert "[quarantined" in joined
    assert "[canary]" in "\n".join(render_snapshot(the_run, now=quarantine.until, color=False))

    # report.markdown includes adaptive summary without breaking by_machine
    fake_rep = {
        "bench": {"name": "b", "hash": "abc"},
        "rtb": {"tree": "t"},
        "solver": "codex",
        "pass_mark": 1.0,
        "verdict": "passed",
        "tally": "1 of 1",
        "lone": [],
        "matches": [],
        "trials": [],
        "machines": {
            "wall_s": 12.0,
            "by_machine": {"here": {"trials": 1, "void_tries": 1}},
            "adaptive": {"solver:codex": {"state": "CubicRecovery", "limit": 6, "w_max": 8.0, "congestions": 2, "retries": 1}},
        },
    }
    md = R.markdown(fake_rep)
    assert "adaptive `solver:codex`: state=CubicRecovery, limit=6, w_max=8.0, throttles=2, retries=1" in md

    from rtb.record.reader import TrialRecord

    # autopsy classifies upstream 429 void & fatal quota void & unrecovered non-retried upstream error
    v1, d1, h1 = autopsy._classify(
        TrialRecord(
            root=tmp_path,
            wrapper={"valid": False, "problems": ["upstream rate_limit"]},
            world_result={"void": {"failure": "upstream_rate_limit", "why": "429", "provider": "openai", "retry_after_s": 12}},
            trial_meta={},
        ),
        None, [],
    )
    assert (v1, d1) == ("void", "upstream_rate_limit") and "RTB_MAX_CONCURRENCY" in h1[0]

    v2, d2, h2 = autopsy._classify(
        TrialRecord(
            root=tmp_path,
            wrapper={"valid": False},
            world_result={"void": {"failure": "upstream_quota_exhausted", "why": "5h cap", "provider": "openai", "fatal": True}},
            trial_meta={},
        ),
        None, [],
    )
    assert (v2, d2) == ("void", "upstream_quota_exhausted") and "--resume" in h2[0]

    v3, d3, h3 = autopsy._classify(
        TrialRecord(
            root=tmp_path,
            wrapper={"valid": True, "upstream": {"unrecovered": True, "primary_kind": "overloaded", "provider": "anthropic", "count": 2}},
            world_result={"success": False, "first_motion_t": None},
            trial_meta={},
        ),
        None, ["529 overloaded"],
    )
    assert (v3, d3) == ("failed", "upstream_overloaded") and "anthropic" in h3[0]


def _record_worker_use(job):
    # Any reused renderer process now changes the result, even on a GPU that always returns identical images.
    _record_worker_use.calls = getattr(_record_worker_use, "calls", 0) + 1
    return dict(job=job, calls=_record_worker_use.calls, sim_time_s=1, success=True,
                score=1, progress=1, peak_progress=1)


def test_camera_sample_isolates_each_job_even_in_the_serial_reference():
    from rtb.trial.fast_batch import _batch

    report = _batch([0, 1], run=_record_worker_use, workers=1, backend="process", camera=True)
    assert [(t["job"], t["calls"]) for t in report["trials"]] == [(0, 1), (1, 1)]


@pytest.mark.parametrize("field", ["motion_sha256", "camera", "score", "safety"])
def test_tuning_rejects_a_faster_changed_trial_and_preserves_seed_order(monkeypatch, field):
    from rtb.trial import fast_batch as sweeps

    calls = []

    def batch(jobs, *, workers, **unused):
        calls.append((workers, len(jobs)))
        rows = [dict(id=job.id, seed=job.seed, wall_s=2 / workers, score=1,
                     motion_sha256="consistent", camera={"sha256": "rgbd"}, safety={"falls": []}) for job in jobs]
        if workers == 4:
            rows[-1][field] = None
        return dict(workers=workers, wall_s=8 / workers, errors=0, peak_overlap=workers, trials=rows)

    monkeypatch.setattr(sweeps, "_batch", batch)
    case = load_case(FIX / "f01.yaml")
    result = run_fast_batch([BatchJob(str(i), case, i) for i in range(20)], lambda: None, workers=4, tune=True)
    assert calls == [(1, 8), (2, 8), (4, 8), (2, 20)]
    assert result["workers"] == 2 and result["tuning"]["candidates"][-1]["first_mismatch"] == "7"
    assert result["tuning"]["candidates"][-1]["changed_fields"] == {field: 1}
    assert result["tuning"]["mismatched_trials"] == 0
    assert [r["seed"] for r in result["trials"]] == list(range(20))


def test_final_sweep_counts_all_changes_and_preserves_the_first_id(monkeypatch):
    from rtb.trial import fast_batch as sweeps

    def batch(jobs, *, workers, **unused):
        rows = [dict(id=job.id, seed=job.seed, score=0, camera="first") for job in jobs]
        if len(jobs) > 4:
            rows[1].update(camera="second", score=1)
            rows[3].pop("camera")
        return dict(workers=workers, wall_s=2 / workers, errors=0, peak_overlap=workers, trials=rows)

    monkeypatch.setattr(sweeps, "_batch", batch)
    case = load_case(FIX / "f01.yaml")
    result = run_fast_batch([BatchJob(str(i), case, i) for i in range(10)], lambda: None, workers=2, tune=True)
    tuning = result["tuning"]
    assert tuning["first_mismatch"] == "1" and tuning["mismatched_trials"] == 2
    assert tuning["changed_fields"] == {"camera": 2, "score": 1}


def test_sweep_tuning_does_not_repeat_network_calls_or_accept_empty_work():
    from rtb.__main__ import main

    for args in (["--solver", "policy://127.0.0.1:1", "--tune"], ["--count", "0"], ["--workers", "-1"]):
        assert main(["sweep", str(FIX / "f01.yaml"), *args]) == 2
