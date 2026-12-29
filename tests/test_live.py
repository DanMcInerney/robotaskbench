"""A live world as its solvers meet it (rtb/trial/live.py, channel.py): spoken to on its Unix socket while it runs."""

import json
import tempfile
import threading
import time
from pathlib import Path

import pytest

from rtb.box import signals
from rtb.core.case import Case, load_case
from rtb.fake.plant import KinematicPlant
from rtb.kits.wire import Wire
from rtb.trial.channel import MAX_LINE, MOST_OPEN, Channel, ready
from tests.live import Ask, living
from tests.test_radio import team

FIX = Path(__file__).parent / "fixtures"
pytestmark = pytest.mark.clock


def soon(fixture: str, limit_s: float):
    return load_case(FIX / f"{fixture}.yaml").with_limit(limit_s)


class Drives(Wire):
    """A wire whose client sends one command as it connects, and then only listens."""

    logs_commands = True

    def __init__(self, command: dict):
        super().__init__("here")
        self.orders, self.carried = [command], []

    def waiting(self):
        return bool(self.orders)

    def receive(self, ep, plant):
        if not self.is_cut:
            for order in self.orders:
                ep.sides["robot"].command(order)
            self.orders = []

    def send(self, ep, plant):
        self.carried.append((ep.t, self.is_cut))

    def address(self):
        return {}


def test_a_solver_is_judged_by_its_close_and_what_it_says_is_in_its_record(tmp_path):
    with living(KinematicPlant(), soon("f01", 30), out_dir=tmp_path / "out") as (at, result):
        with Ask(at["robot"]) as ask:
            status = ask("status")
            assert status["over"] is False and status["limit_s"] == 30 and set(status) == {"t", "over", "limit_s"}
            assert ask("task")["say"] == "Go to the kitchen."
            assert ask("usage", usd=0.03, turns=2) == {"ok": True}
            heard = signals.inspect_line(json.dumps(ask("signal", kind="rate_limit", retry_after_s=12, provider="openai")))
            assert (heard.kind, heard.source) == ("rate_limit", "task_channel")  # as the run hears `rtb-task` print it
            assert ask("report", answer="kitchen")["ok"] is False  # this case asks nothing
            assert ask("radio")["ok"] is False  # and has no radio
            assert ask("close", task=2)["ok"] is False
            assert ask("close", task=1) == {"ok": True}
            assert "is over" in ask("close", task=1)["reason"]
            assert ask("usage", usd=0.07, turns=5) == {"ok": True}
    assert result["success"] is False and result["claim"]["held_at_close"] is False
    assert result["client_connected"] and result["client_closed_t"] is not None
    assert (result["cost"]["usd"], result["cost"]["turns"], result["cost"]["tokens_in"]) == (0.07, 5, None)
    [told] = result["upstream_signals"]
    assert (told["kind"], told["retry_after_s"], told["provider"]) == ("rate_limit", 12.0, "openai")
    assert json.loads((tmp_path / "out" / "world" / "result.json").read_text()) == json.loads(json.dumps(result))


def test_a_chain_goes_from_task_to_task_as_each_is_closed(tmp_path):
    case = load_case(FIX / "f02.yaml")
    n = len(case.tasks)
    with living(KinematicPlant(), case, out_dir=tmp_path / "out") as (at, result), Ask(at["robot"]) as ask:
        for k in range(1, n + 1):
            while (task := ask("task"))["n"] != k:
                time.sleep(0.02)
            assert task["say"] == case.tasks[k - 1].say and task["closed"] is False
            assert ask("close", task=k)["ok"]
    assert len(result["tasks"]) == n
    events = [json.loads(line) for line in (tmp_path / "out" / "events.jsonl").read_text().splitlines()]
    assert [(e["state"], e.get("k")) for e in events] == [*(("running", k) for k in range(2, n + 1)), ("settling", None)]


@pytest.mark.parametrize("range_m, heard", [(20.0, [{"from": "scout", "text": "come"}]), (1.0, [])])
def test_a_sender_is_never_told_whom_its_radio_message_reached(range_m, heard):
    radio = {"range_m": range_m, "through_walls": True, "latency_ms": 10.0, "kbps": 250.0}
    case = Case.model_validate({**team("fake", "point", scout="hall", runner="living"), "radio": radio})
    with living(KinematicPlant(), case.with_limit(3), sides=("scout", "runner")) as (at, _):
        with Ask(at["scout"]) as scout, Ask(at["runner"]) as runner:
            assert scout("radio", text="come") == {"ok": True}
            time.sleep(0.3)
            assert runner("radio") == {"ok": True, "messages": heard}
            assert scout("close") == {"ok": True} == runner("close")


def test_what_is_no_request_is_refused_and_the_world_goes_on():
    with living(KinematicPlant(), soon("f01", 30)) as (at, result):
        with Ask(at["robot"]) as ask:
            for wrong in (b"not json", b"[1]", b"{}", b"[" * 60_000, b'{"op": "observe"}', b'{"op": "command"}',
                          b'{"op": "close", "task": true}', b'{"op": "usage", "usd": -1}',
                          b'{"op": "usage", "usd": NaN}',
                          b'{"op": "signal", "kind": "world_void"}', b'{"op": "status", "side": "b"}', b"\xff\xfe",
                          json.dumps({"op": "report", "answer": "x" * 201}).encode()):
                ask.send(wrong + b"\n")
                assert ask.heard()["ok"] is False, wrong
            ask.send(b"x" * (MAX_LINE + 10))
            assert "at most" in ask.heard()["reason"] and ask.heard() is None  # hung up on
        crowd = [Ask(at["robot"]) for _ in range(MOST_OPEN)]
        with Ask(at["robot"]) as one_more:
            assert "connections at once" in one_more.heard()["reason"]
        for one in crowd:
            one.__exit__()
        with Ask(at["robot"]) as ask:
            assert ask("close") == {"ok": True}
    assert result["clock"]["lag_flagged"] is False


def test_a_solver_that_closes_its_connections_can_open_another_at_once():
    """However many it had: the world reads that they have closed before it counts the new one."""
    with tempfile.TemporaryDirectory() as folder:  # a socket's path is at most 108 bytes
        channel = Channel(f"{folder}/tasks")

        def answer() -> None:
            while (came := ready([channel], 0)) is not None:
                channel.take(came, lambda request: {"ok": True})

        crowd = [Ask(channel.path) for _ in range(MOST_OPEN)]
        answer()
        for one in crowd:
            one.send(b'{"op": "status"}\n')
            one.__exit__()
        with Ask(channel.path) as ask:
            ask.send(b'{"op": "status"}\n')
            answer()
            assert ask.heard() == {"ok": True}
        channel.close()


def test_a_flood_holds_up_neither_the_world_nor_the_other_side():
    stop = threading.Event()
    with living(KinematicPlant(), soon("v01", 3), sides=("a", "b")) as (at, result):
        def flood() -> None:
            with Ask(at["a"]) as ask:
                while not stop.is_set():
                    try:
                        ask.send(b'{"op": "status"}\n' * 200)
                        for _ in range(200):
                            ask.heard()
                    except OSError:
                        return
        flooding = threading.Thread(target=flood, daemon=True)
        flooding.start()
        slowest = 0.0
        with Ask(at["b"]) as ask:
            for _ in range(100):
                asked = time.perf_counter()
                assert ask("status")["over"] is False
                slowest = max(slowest, time.perf_counter() - asked)
        stop.set()
    assert slowest < 0.2 and result["clock"]["max_lag_s"] < 0.05, (slowest, result["clock"])


def test_each_side_speaks_only_for_itself():
    with living(KinematicPlant(), soon("v01", 3), sides=("a", "b")) as (at, result):
        with Ask(at["b"]) as b:
            assert b("usage", usd=0.5) == {"ok": True} and b("close") == {"ok": True}
    a, b = result["sides"]["a"], result["sides"]["b"]
    assert (a["client_connected"], b["client_connected"]) == (False, True)
    assert b["client_closed_t"] < 1 and a["client_closed_t"] is None
    assert a["cost"]["usd"] is None and b["cost"]["usd"] == 0.5


def test_a_late_close_and_the_last_bill_are_kept_in_the_saved_result(tmp_path):
    case = soon("f01", 0.5)
    saved = tmp_path / "out" / "world" / "result.json"
    with living(KinematicPlant(), case, out_dir=tmp_path / "out", linger_s=20) as (at, result):
        with Ask(at["robot"]) as ask:
            ask("status")
            while not saved.exists():
                time.sleep(0.05)
            assert "client_closed_late_t" not in json.loads(saved.read_text())
            assert ask("usage", usd=1.5) == {"ok": True}
            assert ask("close")["ok"] is False  # which ends the wait for it
    kept = json.loads(saved.read_text())
    assert kept["cost"]["usd"] == 1.5 and kept["client_closed_late_t"] >= 0.5 and kept["client_closed_t"] is None


@pytest.mark.parametrize("speaks", [False, True])
def test_its_owner_can_stop_a_world_that_waits_and_one_that_plays(speaks):
    stop = threading.Event()
    with living(KinematicPlant(), load_case(FIX / "f01.yaml"), stop=stop, linger_s=60) as (at, result):
        if speaks:
            with Ask(at["robot"]) as ask:
                assert ask("start") == {"ok": True}
        stop.set()
    assert result["stopped_by"] == "owner" and result["sim_time_s"] < 5 and result["client_connected"] is False


def test_a_world_nobody_comes_to_is_over_before_it_began():
    with living(KinematicPlant(), load_case(FIX / "f01.yaml"), first_word_s=0.3) as (_, result):
        pass
    assert result["sim_time_s"] == 0 and result["client_connected"] is False and result["success"] is False


def test_a_robots_own_interface_starts_the_clock_and_is_cut_as_its_solvers_part_ends():
    wire = Drives({"verb": "move_by_speed", "vx": 0.5, "ttl_s": 5})
    with living(KinematicPlant(), soon("f01", 5), wires={"robot": wire}) as (at, result):
        with Ask(at["robot"]) as ask:
            while ask("status")["t"] < 0.5:
                time.sleep(0.02)
            assert ask("close") == {"ok": True}
    assert result["path_m"] > 0.1 and wire.is_cut
    closed = result["client_closed_t"]
    assert all(cut == (t > closed + 1e-6) for t, cut in wire.carried), (closed, wire.carried)


def test_the_house_plays_a_side_against_a_solver_or_alone():
    case = soon("v01", 1.5)
    with living(KinematicPlant(), case, sides=("a",), house={"b": "reference"}) as (at, met):
        with Ask(at["a"]) as ask:
            assert ask("status")["over"] is False
    a, b = met["sides"]["a"], met["sides"]["b"]
    assert b["path_m"] > 0.2 > a["path_m"] and b["cost"]["usd"] == 0.0 and "client_connected" not in b
    lone_case = soon("f01", 1.5)
    with living(KinematicPlant(), lone_case, sides=(), house={"robot": "reference"}) as (_, lone):
        pass
    assert lone["path_m"] > 0.2 and lone["clock"]["wall_s"] == pytest.approx(lone["sim_time_s"], abs=0.2)
    with pytest.raises(ValueError, match="solver's, with a task channel, or the house's"):
        with living(KinematicPlant(), case, sides=("a",)):
            pass
