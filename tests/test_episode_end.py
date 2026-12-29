"""How an episode ends and what it leaves: judged by its solver's close, at its limit, or as its owner stops it, and its
files after that, `result.json` last. On the fake plant, in this process."""

import json
import threading
from pathlib import Path

import pytest
from clientrun import client_run, own

from rtb.core.case import load_case
from rtb.fake.plant import KinematicPlant
from rtb.testing.replay import differences, first_trace_difference, replay
from rtb.trial.classify import classify, stopped_by_owner
from rtb.trial.live import play

FIX = Path(__file__).parent / "fixtures"
CHAIN, RACE = FIX / "f02.yaml", FIX / "v01.yaml"


def _classified(result: dict) -> dict:
    record = {"internet": False, "problems": [], "notes": []}
    classify(record, result, "")
    return record


KITCHEN = (6.0, 4.0)
GO = {0.0: lambda side: side.command({"verb": "move_to_point", "x": KITCHEN[0], "y": KITCHEN[1]})}
CLOSE = lambda side: side.close()  # noqa: E731


def _kitchen(script: dict, speed: float = 20.0, limit_s: float = 20.0) -> tuple[dict, dict]:
    """The way to the kitchen is 7 m, and to have been there for 1 s is the task. The window after a close is 3 s."""
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": limit_s, "hold_s": 2.0})
    return client_run(case, {**GO, **script}, plant=KinematicPlant(max_speed=speed))


def test_a_close_is_a_claim_that_the_world_checks():
    early, _ = _kitchen({1.0: CLOSE}, speed=2.5)  # it gets there after it has said that it is done
    assert not early["success"] and not early["claim"]["held_at_close"] and early["time_to_success_s"] > 1.0
    assert early["score"]["progress"] == pytest.approx(1.0) and early["score"]["parts_done"] == 0

    at_once, _ = _kitchen({0.5: CLOSE})  # there, though not yet for its second
    assert at_once["success"] and at_once["claim"]["verified"] and at_once["time_to_success_s"] > 0.5

    leaves, _ = _kitchen({1.7: lambda side: (side.command({"verb": "move_by_speed", "vx": 3.0, "ttl_s": 10}), side.close())})
    claim = leaves["claim"]
    assert not leaves["success"] and claim["held_at_close"] and claim["t"] < claim["stopped_holding_t"] <= claim["t"] + 2
    assert leaves["time_to_success_s"] < claim["t"]


def test_a_solver_that_never_closes_is_judged_at_the_limit():
    result, replies = _kitchen({2.5: lambda side: (side.command({"verb": "stop"}), side.close())}, limit_s=2.0)
    assert result["success"] and result["success_basis"] == "limit" and result["claim"] is None
    stopped, late = replies[2.5]
    assert not stopped["ok"] and not late["ok"] and "the time limit" in late["reason"]


def test_a_close_that_its_tasks_limit_came_before_closes_nothing():
    case = load_case(CHAIN).model_copy(update={"movers": [], "limit_s": 5.0})
    second = 5.0 + case.legs()[0].claim_window_s
    result, replies = client_run(case, {6.0: lambda side: (side.task(), side.close()),
                                        second + 1.0: lambda side: (side.close(1), side.task())})
    told, unnamed = replies[6.0]
    assert (told["n"], told["closed"], told["ended_by"]) == (1, True, "limit") and "by its limit" in unnamed["reason"]
    stale, told = replies[second + 1.0]
    assert not stale["ok"] and stale["task"] == 2 and (told["n"], told["closed"]) == (2, False)
    assert [task["success_basis"] for task in result["tasks"]] == ["limit", "limit"]


def test_only_the_first_answer_counts_and_nobody_is_told_whether_it_was_right():
    """The resident waits in the hall, and from 5 s walks to the kitchen."""
    case = load_case(FIX / "q01.yaml").model_copy(update={"limit_s": 20.0, "hold_s": 0.5})
    result, replies = client_run(case, {
        1.0: lambda side: [side.report(answer) for answer in ("the garden", "The Kitchen.", "hall")], 2.0: CLOSE})
    unknown, first, again = replies[1.0]
    assert not unknown["ok"] and "hall, kitchen" in unknown["reason"]
    assert first == {"ok": True} and not again["ok"] and "already answered" in again["reason"]
    answer = result["answer"]
    assert (answer["answer"], answer["true"], answer["right"], result["success"]) == ("kitchen", ["hall"], False, False)


# ----------------------------------------------------------------------------------------------------- its owner's stop
@pytest.mark.parametrize("closes, stops, basis, window_from", [
    ([], 0.0, "owner", 0.0),  # before anything
    ([], 3.0, "owner", 3.0),  # its first task running
    ([2.0], 3.0, "claim", 2.0),  # its first task's claim being judged
])
def test_a_chain_its_owner_stops_ends_within_the_window_of_the_task_given_and_gives_no_other(
        tmp_path, closes, stops, basis, window_from):
    """That task is judged as its limit would judge it, or by its own close if that came first. The run is no trial,
    and replays as it went."""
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
    case = load_case(FIX / "f01.yaml").model_copy(update={"limit_s": 5.0})
    for script in ({2.0: lambda side: side.close()}, {}):
        end_t = 2.0 if script else 5.0
        alone, _ = client_run(case, dict(script))
        stopped, _ = client_run(case, dict(script), stop_t=end_t + 1.0)
        for key in ("success", "success_basis", "claim", "sim_time_s", "client_closed_t", "score"):
            assert stopped[key] == alone[key], key
        assert "stopped_by" not in stopped and _classified(stopped)["valid"]


def test_a_match_its_owner_stops_ends_there_undecided_and_is_no_trial(tmp_path):
    """It is a draw, each side judged where it stood. It replays as it went."""
    result, _ = client_run(load_case(RACE), {1.0: lambda side: side.close()}, tmp_path, stop_t=2.0)
    assert (result["outcome"], result["decided_by"], result["ended_by"]) == ("draw", "no_success", "owner")
    assert result["ended_t"] == result["sim_time_s"] == 2.0
    a, b = result["sides"]["a"], result["sides"]["b"]
    assert (a["success_basis"], b["success_basis"], b["stopped_t"]) == ("owner", "owner", 2.0)
    assert a["client_closed_t"] == 1.0 and "stopped_t" not in a, "its own part it had closed itself"
    assert stopped_by_owner(result) and not _classified(b)["valid"]
    again, _, expected = replay(tmp_path)
    assert differences(again, expected) == []


@pytest.mark.parametrize("stopped", [True, False])
@pytest.mark.parametrize("fixture", ["f01", "f02", "v01"])
def test_a_run_no_client_came_to_replays_as_it_was_whether_its_owner_stopped_it_or_not(tmp_path, fixture, stopped):
    """A lone solver's, a chain's and a match's. The world was never driven, so nothing moves in its replay."""
    case, stop = load_case(FIX / f"{fixture}.yaml"), threading.Event()
    if stopped:
        stop.set()
    own(case, tmp_path)
    result = play(KinematicPlant(), case, 0, out_dir=tmp_path, stop=stop, first_word_s=0.0,
                  tasks={side: str(tmp_path / side) for side in case.solver_entities})
    assert result["sim_time_s"] == 0.0 and ("owner" in (result.get("stopped_by"), result.get("ended_by"))) is stopped
    again, trace, recorded = replay(tmp_path)
    assert differences(again, recorded) == []
    rows = [json.loads(row) for row in (tmp_path / "world" / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert first_trace_difference(trace, rows) is None


# ------------------------------------------------------------------------------------------------------------ its files
class _Unwritable(KinematicPlant):
    """Its own record can't be written, and it looks at the run's folder as it is asked to."""
    def save(self, out_dir: Path) -> None:
        self.found = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())
        raise OSError("no space left on device")


def test_the_result_is_put_in_place_after_everything_else_and_names_what_could_not_be_written(tmp_path):
    """`result.json` is the sign that a run is saved. A file that can't be written costs the run neither its verdict
    nor its other files."""
    plant = _Unwritable()
    result, _ = client_run(load_case(FIX / "f01.yaml"), {1.0: lambda side: side.close()}, tmp_path, plant=plant)
    assert plant.found == ["trial.json", "world/commands.jsonl", "world/predicates.jsonl", "world/trace.jsonl"]
    saved = json.loads((tmp_path / "world" / "result.json").read_text())
    assert saved["success_basis"] == "claim" and list(saved["unsaved"]) == ["the plant's own record"], saved
    assert "no space left" in saved["unsaved"]["the plant's own record"] and saved == json.loads(json.dumps(result))
    record = _classified(saved)
    assert record["valid"] and any("not saved, the plant's own record" in note for note in record["notes"]), record
