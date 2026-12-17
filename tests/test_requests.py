"""What a client sends, read once as a request of its own kind (rtb/core/requests.py): whatever is none is refused and
goes no further, and what is one is logged, and replays, as what it was. And the client's own half of the bridge
(rtb/core/bridge_client.py). On the fake plant."""

import json
import threading
import time
from pathlib import Path

import pytest
import zmq
from clientrun import client_run

from rtb.core.bridge import free_endpoint, serve_episode
from rtb.core.bridge_client import BridgeClient
from rtb.core.case import load_case
from rtb.core.requests import MAX_TEXT, Command
from rtb.fake.plant import KinematicPlant
from rtb.record.poses import COMMAND_CHARS, _text
from rtb.testing.replay import differences, replay

FIX = Path(__file__).parent / "fixtures"
DEEP = "[" * 2000 + "1" + "]" * 2000

# Each a JSON object with an op of the bridge's, and no request of that op's kind.
NO_REQUESTS = {
    "an answer nested 2,000 deep": '{"op": "report", "answer": %s}' % DEEP,
    "a command nested 2,000 deep": '{"op": "command", "cmd": {"verb": "stop", "x": %s}}' % DEEP,
    "a command that is a deep list": '{"op": "command", "cmd": %s}' % DEEP,
    "a command that is no object": '{"op": "command", "cmd": "stop"}',
    "a verb that is no string": '{"op": "command", "cmd": {"verb": {"stop": 1}}}',
    "a number that is none": '{"op": "command", "cmd": {"verb": "move_by_speed", "vx": NaN}}',
    "a number beyond any float": '{"op": "command", "cmd": {"verb": "move_by_speed", "vx": 1%s}}' % ("0" * 400),
    "a string too long": '{"op": "command", "cmd": {"verb": "stop", "x": "%s"}}' % ("x" * (MAX_TEXT + 1)),
    "a name too long": '{"op": "command", "cmd": {"verb": "stop", "%s": 1}}' % ("x" * (MAX_TEXT + 1)),
    "an answer too long": '{"op": "report", "answer": "%s"}' % ("x" * (MAX_TEXT + 1)),
    "a forged radio sender": '{"op":"radio","text":"hello","from":"other"}',
    "a radio override": '{"op":"radio","text":"hello","range_m":10000}',
    "a radio payload that is no string": '{"op":"radio","text":{}}',
    "an answer that is no string": '{"op": "report", "answer": 3}',
    "an op that is no string": '{"op": ["close"]}',
    "a close of what is no task's number": '{"op": "close", "task": true}',
    "usage that is no number": '{"op": "usage", "turns": "many"}',
}


@pytest.mark.xdist_group("realtime")
def test_a_message_that_is_no_request_is_refused_and_costs_the_run_none_of_its_record(tmp_path):
    """Each of `NO_REQUESTS` is refused, saying why, and nothing of it is kept: the run goes on, is judged and saved,
    and its log has the one command and the one answer that were. Before, the first alone left a run with no result."""
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 20.0, "hold_s": 0.5})
    endpoint, ready = free_endpoint(), threading.Event()
    server = threading.Thread(target=lambda: serve_episode(KinematicPlant(), case, 0, endpoint=endpoint, linger_s=0.0,
                                                           out_dir=tmp_path, on_ready=ready.set))
    server.start()
    assert ready.wait(30)
    raw = zmq.Context.instance().socket(zmq.REQ)
    raw.setsockopt(zmq.LINGER, 0)
    raw.setsockopt(zmq.RCVTIMEO, 5000)
    raw.connect(endpoint)
    try:
        for what, message in NO_REQUESTS.items():
            raw.send_string(message)
            reply = raw.recv_json()
            assert reply["ok"] is False and reply["reason"], (what, reply)
    finally:
        raw.close()
    with BridgeClient(endpoint, timeout_ms=5000) as client:
        assert client.command(verb="move_to_point", x=1.0, y=0.0)["ok"]
        assert client.report("kitchen")["ok"] is False  # f01 asks no question
        assert client.done()["ok"]
    server.join(timeout=15)
    result = json.loads((tmp_path / "world" / "result.json").read_text())
    rows = [json.loads(line) for line in (tmp_path / "world" / "commands.jsonl").read_text().splitlines()]
    assert result["success_basis"] == "claim" and "unsaved" not in result, result
    assert [(row["kind"], row["cmd"], row["ok"]) for row in rows] == [
        ("command", {"verb": "move_to_point", "x": 1.0, "y": 0.0}, True), ("report", {"report": "kitchen"}, False)]
    assert (result["commands_sent"], result["refusals"]) == (2, 1)


def test_the_pose_logs_text_of_a_command_costs_the_same_however_its_values_are_nested():
    """`poses.jsonl` is written on the world's thread, so a command's text never walks a value: an in-process agent's can
    be nested as deep as it likes. Nor does it walk more arguments than it has room for."""
    deep = json.loads(DEEP)

    class Counted(dict):
        given = 0

        def items(self):
            for item in super().items():
                self.given += 1
                yield item

    assert _text(Command({"verb": "drive", "v": 0.25, "to": "hall", "path": deep})) == "drive(v=0.25, to=hall, path=...)"
    many = Counted({"verb": "drive", **{f"a{i}": i for i in range(5000)}})
    assert _text(Command(many)).startswith("drive(a0=0, a1=1, ") and many.given <= COMMAND_CHARS


def test_a_refused_command_that_reads_as_a_close_or_an_answer_replays_as_the_refused_command_it_was(tmp_path):
    """A chain's client sends a command `{"close": 0}`, which its robot refuses, then closes each task itself. The run
    replays as it went, from its log, whose rows say what each is. Before they did, the refused command replayed as a
    close of the first task, at its tick."""
    case = load_case(FIX / "f02.yaml")
    given = 2.0 + case.legs()[0].claim_window_s  # the second task
    result, _ = client_run(case, {1.0: lambda side: side.command({"close": 0}), 2.0: lambda side: side.close(),
                                  given + 1.0: lambda side: side.close()}, tmp_path)
    assert [task["ended_t"] for task in result["tasks"]] == [2.0, given + 1.0]
    log = tmp_path / "world" / "commands.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(row["kind"], row["cmd"], row["ok"]) for row in rows] == [
        ("command", {"close": 0}, False), ("close", {"close": 0}, True)]
    again, trace, expected = replay(tmp_path)
    assert differences(again, expected) == []
    assert [task["ended_t"] for task in again["tasks"]] == [2.0, given + 1.0]
    assert trace == [json.loads(line) for line in (tmp_path / "world" / "trace.jsonl").read_text().splitlines()]


def test_a_client_asks_once_and_asks_again_on_a_new_socket_after_an_answer_that_never_came():
    """A close that timed out is never sent again by the client itself, which can't know whether it was taken, and the
    client goes on: its next request is answered, and by its own answer, not the late one of the request given up on."""
    endpoint, came = free_endpoint(), []
    router = zmq.Context.instance().socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    router.setsockopt(zmq.RCVTIMEO, 5000)
    router.bind(endpoint)

    def answer_the_second_first() -> None:
        requests = [router.recv_multipart() for _ in range(2)]
        for peer, empty, message in reversed(requests):
            came.append(json.loads(message))
            router.send_multipart([peer, empty, json.dumps({"to": json.loads(message)["op"]}).encode()])

    server = threading.Thread(target=answer_the_second_first)
    server.start()
    try:
        with BridgeClient(endpoint, timeout_ms=500) as client:
            with pytest.raises(zmq.Again):
                client.done(1)
            client.timeout_ms = 5000
            assert client.status() == {"to": "status"}
            server.join(timeout=10)
            assert router.poll(100) == 0, "a request was sent again"
    finally:
        router.close()
    assert came == [{"op": "status"}, {"op": "close", "task": 1}]
    assert client.sock is None, "its `with` let the socket go"


@pytest.mark.xdist_group("realtime")
def test_one_client_takes_a_chain_from_its_hello_to_its_last_close(tmp_path):
    """As `BridgeClient`'s own text goes about it, with its socket let go of half way: the tasks by their numbers, each
    closed by its own. A close sent again, as one whose answer was lost would be, is refused and closes nothing: not
    while its claim is judged, nor once the next task is given; nor does a close of a task not given yet."""
    case = load_case(FIX / "f02.yaml").model_copy(update={"movers": [], "hold_s": 0.5})
    endpoint, ready, out = free_endpoint(), threading.Event(), {}
    server = threading.Thread(target=lambda: out.update(serve_episode(
        KinematicPlant(), case, 0, endpoint=endpoint, linger_s=0.0, on_ready=ready.set)))
    server.start()
    assert ready.wait(30)
    with BridgeClient(endpoint, timeout_ms=5000) as robot:
        assert robot.hello()["several"] is True
        first = robot.task()
        assert (first["n"], first["closed"]) == (1, False) and "ended_by" not in first
        early = robot.done(2)
        assert (early["ok"], early["task"]) == (False, 1) and "task 2 has not been given" in early["reason"], early
        closed = robot.done(first["n"])
        assert closed["ok"] and closed["more"]
        robot.disconnect()
        again = robot.done(first["n"])
        assert not again["ok"] and again["next_t"] == closed["next_t"], again
        assert (robot.task()["closed"], robot.task()["ended_by"]) == (True, "close")
        while robot.task()["closed"]:
            assert not robot.status()["over"]
            time.sleep(0.02)
        late = robot.done(first["n"])
        assert (late["ok"], late["task"]) == (False, 2) and "by its close" in late["reason"], late
        second = robot.task()
        assert (second["n"], second["closed"]) == (2, False), "the stale close left the second task running"
        last = robot.done(second["n"])
        assert last == {"ok": True}
        assert robot.done(second["n"])["ok"] is False and robot.status()["over"]
    server.join(timeout=15)
    assert not server.is_alive()
    assert [task["success_basis"] for task in out["tasks"]] == ["claim", "claim"]
    assert out["client_closed_t"] == out["tasks"][1]["ended_t"] and "client_closed_late_t" not in out
    assert out["refusals"] == 0, "no robot refused a close"


def test_a_close_that_its_tasks_limit_came_before_closes_nothing_and_says_the_limit_ended_it():
    """Task 1 reaches its limit, and its close comes once task 2 is given: refused, naming task 2, which runs to its own
    limit. Through the window what is told of task 1 says the limit ended it. A close that names no task is taken
    for whichever is given, as it always was."""
    case = load_case(FIX / "f02.yaml").model_copy(update={"movers": [], "limit_s": 5.0})
    given = 5.0 + case.legs()[0].claim_window_s
    asks = {6.0: lambda side: (side.task(), side.close()), given + 1.0: lambda side: (side.close(1), side.task())}
    result, replies = client_run(case, asks)
    told, unnamed = replies[6.0]
    assert (told["n"], told["closed"], told["ended_by"]) == (1, True, "limit")
    assert not unnamed["ok"] and "by its limit" in unnamed["reason"], unnamed
    stale, told = replies[given + 1.0]
    assert (stale["ok"], stale["task"]) == (False, 2) and "by its limit" in stale["reason"], stale
    assert (told["n"], told["closed"]) == (2, False) and "ended_by" not in told
    assert [(task["success_basis"], task["ended_t"]) for task in result["tasks"]] == [("limit", 5.0), ("limit", given + 5.0)]
    closed, replies = client_run(case, {6.0: lambda side: None, given + 1.0: lambda side: side.close()})
    assert replies[given + 1.0] == {"ok": True} and closed["client_closed_t"] == given + 1.0
