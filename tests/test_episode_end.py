"""How an episode ends, and what it leaves: its owner's stop in each phase, which is no solver's close, and the run's
files, `result.json` last. On the fake plant, in process but for the world's own process and the bridge's own thread."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml
from clientrun import client_run, own

from rtb.core import bridge
from rtb.core.bridge import serving
from rtb.core.bridge_client import BridgeClient
from rtb.core.case import load_case
from rtb.core.ending import ENDED, WorldServed, read
from rtb.core.voids import void_of
from rtb.fake.plant import KinematicPlant
from rtb.trial.classify import classify
from rtb.testing.replay import differences, first_trace_difference, replay

FIX = Path(__file__).parent / "fixtures"
CHAIN, RACE = FIX / "f02.yaml", FIX / "v01.yaml"


def _classified(result: dict) -> dict:
    record = {"internet": False, "problems": [], "notes": []}
    classify(record, result, "")
    return record


# When the chain's client closes its first task, if it does; when its owner stops it; then what the first task and the
# whole are judged on, when the episode ends, past its stop, and whether the owner's stop is what ended it.
@pytest.mark.parametrize("closes, stops, basis, window_from", [
    ([], 0.0, "owner", 0.0),  # before anything
    ([], 3.0, "owner", 3.0),  # its first task running
    ([2.0], 3.0, "claim", 2.0),  # its first task's claim being judged
])
def test_a_chain_its_owner_stops_ends_within_the_window_of_the_task_given_and_gives_no_other(
        tmp_path, closes, stops, basis, window_from):
    """Stopped, a chain ends once the task given has had its window, judged as its limit would judge it, or by its own
    close if that came first. No other is given, the result says who stopped it and when, no close is made up for the
    solver, the run is no trial, and it replays as it went."""
    case = load_case(CHAIN)
    window = case.legs()[0].claim_window_s
    result, _ = client_run(case, {t: lambda side: side.close() for t in closes}, tmp_path, stops)
    (only,) = result["tasks"]
    assert (only["success_basis"], only["ended_t"]) == (basis, window_from), only
    assert result["sim_time_s"] == pytest.approx(window_from + window) and not result["success"]
    assert (result["stopped_by"], result["stopped_t"], result["client_closed_t"]) == ("owner", stops, None)
    record = _classified(json.loads((tmp_path / "world" / "result.json").read_text()))
    assert not record["valid"] and record["problems"] == [
        f"the world was stopped at {stops:g} s by whoever ran it, not by a close or the limit"]
    again, _, expected = replay(tmp_path)
    assert differences(again, expected) == [] and again["sim_time_s"] == result["sim_time_s"]


def test_a_stop_after_the_solvers_own_end_changes_nothing_of_its_result():
    """Its last close made, or its limit come, an episode stopped in the window that follows is the one it would have
    been."""
    case = load_case(FIX / "f01.yaml").model_copy(update={"limit_s": 5.0})
    for script in ({2.0: lambda side: side.close()}, {}):
        end_t = 2.0 if script else 5.0
        alone, _ = client_run(case, dict(script))
        stopped, _ = client_run(case, dict(script), stop_t=end_t + 1.0)
        for key in ("success", "success_basis", "claim", "sim_time_s", "client_closed_t", "score"):
            assert stopped[key] == alone[key], key
        assert "stopped_by" not in stopped and _classified(stopped)["valid"]


def test_a_match_its_owner_stops_ends_there_undecided_and_is_no_trial(tmp_path):
    """A match's ends have no window: stopped, it is a draw by no success, each side judged where it stood, its owner
    named as what ended it, and either side's run is invalid. It replays as it went."""
    from rtb.trial.classify import stopped_by_owner

    result, _ = client_run(load_case(RACE), {1.0: lambda side: side.close()}, tmp_path, stop_t=2.0)
    assert (result["outcome"], result["decided_by"], result["ended_by"]) == ("draw", "no_success", "owner")
    assert result["ended_t"] == result["sim_time_s"] == 2.0
    a, b = result["sides"]["a"], result["sides"]["b"]
    assert (a["success_basis"], b["success_basis"], b["stopped_t"]) == ("owner", "owner", 2.0)
    assert a["client_closed_t"] == 1.0 and "stopped_t" not in a, "its own part it had closed itself"
    assert stopped_by_owner(result) and not _classified(b)["valid"]
    again, _, expected = replay(tmp_path)
    assert differences(again, expected) == []


class _Unwritable(KinematicPlant):
    """A plant whose own record can't be written, and which looks at the run's folder as it is asked to."""

    def save(self, out_dir: Path) -> None:
        self.found = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())
        raise OSError("no space left on device")


def test_the_result_is_put_in_place_after_everything_else_and_names_what_could_not_be_written(tmp_path):
    """`result.json` is the one sign a run is saved, so the rest is there before it. A file that can't be written costs
    the run neither its verdict nor its other files: the result says which, and why."""
    plant = _Unwritable()
    result, _ = client_run(load_case(FIX / "f01.yaml"), {1.0: lambda side: side.close()}, tmp_path, plant=plant)
    # the trial's own file from its start, and the world's record before its result
    assert plant.found == ["trial.json", "world/commands.jsonl", "world/predicates.jsonl", "world/trace.jsonl"], (
        "the result came first"
    )
    saved = json.loads((tmp_path / "world" / "result.json").read_text())
    assert saved["success_basis"] == "claim" and list(saved["unsaved"]) == ["the plant's own record"], saved
    assert "no space left" in saved["unsaved"]["the plant's own record"] and saved == json.loads(json.dumps(result))


# ------------------------------------------------------------------------------------------------ served
def _world(*args) -> subprocess.Popen:
    """The world (`python -m rtb.trial`) in a process of its own, as a trial starts it, once it says it is ready."""
    serve = subprocess.Popen([sys.executable, "-m", "rtb.trial", *map(str, args)],
                             stdout=subprocess.PIPE, text=True, start_new_session=True,
                             env={**os.environ, "RTB_DEBUG": "1"})
    assert any(line.startswith('{"ready"') for line in serve.stdout)
    return serve


def _one_ending(out: Path) -> object:
    """The world's ending, which is the only one its folder has."""
    assert [p.name for p in out.rglob("ended*")] == [ENDED]
    return read(out)


@pytest.mark.xdist_group("realtime")
@pytest.mark.parametrize("number, connects", [(signal.SIGTERM, False), (signal.SIGTERM, True), (signal.SIGINT, True)])
def test_a_world_stopped_by_a_signal_leaves_its_result_at_once(tmp_path, number, connects):
    """The process ctrl or a person runs, on a chain, sent the signal that each sends: waiting for its first request, or
    in its first task. It ends by itself, its result says who stopped it, and gives no second task. Before, SIGTERM
    only ended the linger, so the process ran on until it was killed, with no result, and Ctrl-C left none either."""
    chain = {**yaml.safe_load(CHAIN.read_text(encoding="utf-8")), "world": str(FIX / "flat.yaml"), "hold_s": 0.5}
    (tmp_path / "f02.yaml").write_text(yaml.safe_dump(chain), encoding="utf-8")
    endpoint = bridge.free_endpoint()
    out = tmp_path / "run"
    serve = _world(tmp_path / "f02.yaml", "--endpoint", endpoint, "--run-dir", out)
    try:
        if connects:
            with BridgeClient(endpoint, timeout_ms=10_000) as client:
                assert client.task()["n"] == 1
        serve.send_signal(number)
        serve.communicate(timeout=30)  # its limits are 70 s, and it waits 300 s for a first request
    finally:
        serve.kill()
        serve.wait()
    result = json.loads((out / "world" / "result.json").read_text())
    assert (result["stopped_by"], result["client_connected"], result["client_closed_t"]) == ("owner", connects, None)
    assert len(result["tasks"]) == 1 and result["tasks"][0]["success_basis"] == "owner" and not result["success"]
    assert result["sim_time_s"] == (pytest.approx(result["stopped_t"] + 2.0) if connects else 0.0)
    assert _one_ending(out) == WorldServed() and serve.returncode == 2  # no verdict: its owner stopped it
    assert differences(replay(out)[0], result) == []


@pytest.mark.xdist_group("realtime")
@pytest.mark.parametrize("number, after", [(signal.SIGTERM, "limit"), (signal.SIGINT, "limit"),
                                           (signal.SIGTERM, "close"), (signal.SIGTERM, "a side's close")])
def test_a_world_signalled_once_its_solver_has_ended_closes_with_its_result_as_it_was_and_tells_one_ending(
        tmp_path, number, after):
    """What a trial does once it has the result (rtb/trial/trial.py's `docker stop` of its world), twice over: in
    the linger after a limit, or after a match whose side a closed and whose side b never did; and, as a lone solver's
    close ends the linger before it starts, in its hold window. The run's files were whole when result.json came,
    nothing is stopped that had ended, and the world closes rather than being killed."""
    (a, b), out, match = (bridge.free_endpoint(), bridge.free_endpoint()), tmp_path / "run", after == "a side's close"
    at = ("--endpoint", f"a={a}", "--endpoint", f"b={b}") if match else ("--endpoint", a)
    serve = _world(RACE if match else FIX / "f01.yaml", *at, "--run-dir", out, "--linger", 900,
                       "--limit-s", 0.5 if after == "limit" else 3.0)
    files = {}
    try:
        with BridgeClient(a, timeout_ms=10_000) as client:
            client.status()  # it starts the clock
            if after != "limit":
                assert client.done()["ok"]
            if after != "close":
                while not (out / "world" / "result.json").exists():
                    assert serve.poll() is None
                    time.sleep(0.005)
                files = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
                assert {"world/result.json", "world/trace.jsonl", "trial.json"} <= {p.relative_to(out).as_posix()
                                                                                    for p in files}
            serve.send_signal(number)
            serve.send_signal(number)
            serve.communicate(timeout=60)  # it would linger 900 s
    finally:
        serve.kill()
        serve.wait()
    assert {p: p.read_bytes() for p in files} == files
    result = json.loads((out / "world" / "result.json").read_text())
    side = result["sides"]["a"] if match else result
    assert (side["client_closed_t"] is None) is (after == "limit") and "unsaved" not in result
    assert "stopped_by" not in side and result.get("ended_by") != "owner"
    assert match or result["success_basis"] == ("limit" if after == "limit" else "claim")
    # its verdict's, or none for a run this machine's load voided, and no signal's
    assert _one_ending(out) == WorldServed() and serve.returncode in ((0, 1) if void_of(result) is None else (2,))


@pytest.mark.parametrize("stopped", [True, False])
@pytest.mark.parametrize("fixture", ["f01", "f02", "v01"])
def test_a_run_no_client_came_to_replays_as_it_was_whether_its_owner_stopped_it_or_not(tmp_path, fixture, stopped):
    """A lone solver's, a chain's and a match's, its owner's stop there before anything or its wait for a first request
    over. The world was never driven, so nothing moved in it. Its replay used to be, through a hold window after a stop
    and to the limit without one, so its `sim_time_s`, its score and its record of the movers were another run's."""
    case, stop = load_case(FIX / f"{fixture}.yaml"), threading.Event()
    if stopped:
        stop.set()
    endpoint = bridge.free_endpoint()
    own(case, tmp_path)
    result = bridge.serve_episode(
        KinematicPlant(), case, 0, out_dir=tmp_path, stop=stop, first_request_timeout_s=0.0,
        endpoint=endpoint if case.match is None else {"a": endpoint, "b": bridge.free_endpoint()})
    assert result["sim_time_s"] == 0.0 and ("owner" in (result.get("stopped_by"), result.get("ended_by"))) is stopped
    again, trace, recorded = replay(tmp_path)
    assert differences(again, recorded) == []
    rows = [json.loads(row) for row in (tmp_path / "world" / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert first_trace_difference(trace, rows) is None


LAGGED = {"clock": {"mode": "realtime", "lag_flagged": True, "max_lag_t": 3.0}}
COUNTED = {"clock": {"mode": "realtime", "lag_flagged": False}}
DECIDED = {"outcome": "a_wins", "ended_by": "decision", "ended_t": 2.0}
DRAWN = {"outcome": "draw", "ended_by": "limit", "ended_t": 40.0}


@pytest.mark.parametrize("fixture, result, code, why", [
    ("f01", {**COUNTED, "success": True}, 0, None),
    ("f01", {**COUNTED, "success": False}, 1, None),
    ("f01", {**LAGGED, "success": True}, 2, "void, world_lag"),
    ("f01", {**LAGGED, "success": False}, 2, "void, world_lag"),
    ("f01", {**COUNTED, "success": True, "stopped_by": "owner", "stopped_t": 3.0}, 2, "stopped at 3 s"),
    ("f01", {**COUNTED, "success": False, "stopped_by": "owner", "stopped_t": 0.0}, 2, "stopped at 0 s"),
    ("v01", {**DECIDED, "sides": {"a": COUNTED, "b": COUNTED}}, 0, None),
    ("v01", {**DRAWN, "sides": {"a": COUNTED, "b": COUNTED}}, 1, None),
    ("v01", {**DECIDED, "sides": {"a": COUNTED, "b": LAGGED}}, 2, "void, world_lag"),  # one side's void is the match's
    ("v01", {**DRAWN, "void": {"failure": "camera_failed", "why": "it stopped"}, "sides": {}}, 2, "void, camera_failed"),
    ("v01", {**DRAWN, "ended_by": "owner", "ended_t": 5.0, "sides": {"a": COUNTED, "b": COUNTED}}, 2, "stopped at 5 s"),
])
def test_the_world_exits_by_its_verdict_and_2_where_it_has_none(tmp_path, monkeypatch, capsys, fixture, result, code, why):
    """The world's own `main` (`python -m rtb.trial`), with only the bridge's result given. A void run, lone or a match, and one its owner
    stopped judged nothing whatever their result says of the task: 2 (rtb/exits.py), and why. Each exited 0 or 1, so a
    void run with the task done passed a CI job."""
    from rtb.trial import world as serving
    from rtb.trial.world import main

    def served(*args, on_ready, **kw):
        on_ready()
        return result

    monkeypatch.setattr(serving, "serve_episode", served)
    sides = ["--endpoint", "a=tcp://127.0.0.1:1", "--endpoint", "b=tcp://127.0.0.1:2"] if fixture == "v01" else []
    assert main([str(FIX / f"{fixture}.yaml"), "--run-dir", str(tmp_path), *sides]) == code
    assert read(tmp_path) == WorldServed()  # whatever its code, no failed world
    said = [line for line in capsys.readouterr().err.splitlines() if line.startswith("no verdict: ")]
    assert (said == []) if why is None else (len(said) == 1 and why in said[0]), said


def test_a_live_record_has_a_note_of_each_file_that_could_not_be_written_and_counts_all_the_same():
    """Nothing but the raw result said what a run lacked. A match's own record is tests/test_live_match.py's."""
    record = _classified({**COUNTED, "success": True, "client_connected": True, "client_closed_t": 2.0,
                          "unsaved": {"commands.jsonl": "OSError('no space left')", "the poses": "OSError('quota')"}})
    assert record["valid"] and record["notes"] == ["not saved, commands.jsonl: OSError('no space left')",
                                                   "not saved, the poses: OSError('quota')"], record


class _Breaks(KinematicPlant):
    def step(self, dt: float) -> None:
        raise ZeroDivisionError("the plant's own")


@pytest.mark.xdist_group("realtime")
def test_a_server_that_fails_in_its_thread_raises_its_own_error_to_whoever_served_with_it():
    """`serving` raises the server's error in its caller's thread, in place of what its client made of the silence.
    Before, the thread's error went to stderr alone, and the caller had its client's time out, or nothing."""
    case = load_case(FIX / "f01.yaml")
    with pytest.raises(ZeroDivisionError, match="the plant's own"):
        with serving(_Breaks(), case, 0) as endpoint, BridgeClient(endpoint, timeout_ms=500) as client:
            client.hello()
            for _ in range(3):
                client.status()


@pytest.mark.xdist_group("realtime")
def test_serving_stops_its_episode_when_its_block_ends_and_closes_nothing_for_its_client():
    case = load_case(FIX / "f02.yaml").model_copy(update={"movers": [], "hold_s": 0.5})
    result = {}
    with serving(KinematicPlant(), case, 0, result=result) as endpoint, BridgeClient(endpoint) as client:
        client.hello()
    assert result["stopped_by"] == "owner" and result["client_closed_t"] is None and len(result["tasks"]) == 1
