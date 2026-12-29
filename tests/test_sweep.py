"""Many simulated trials at once, none on the real clock (`rtb sweep`, rtb/trial/fast_batch.py), and the client that asks a
policy's server for its next action."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from rtb.core.agents import AGENTS
from rtb.core.case import load_case
from rtb.trial.fast_batch import BatchJob, run_fast_batch
from rtb.trial.step_locked import StepLockedPolicyClient

FIX = Path(__file__).resolve().parent / "fixtures"


def test_the_policy_client_recovers_from_429_and_503():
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
        sl = StepLockedPolicyClient(f"policy://127.0.0.1:{port}")
        sl.reset(case, None, obs)
        assert len(sl.act(obs)) == 1 and call_count["n"] == 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_trial_that_breaks_costs_the_others_nothing():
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
