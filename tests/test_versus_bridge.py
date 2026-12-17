"""The bridge serves a match one endpoint per solver, each bound to its side (fake plant, tests/fixtures/v01.yaml).

Here v01's finish is moved up to 2 m from the start line (`NEAR`), so a robot driving down its lane at 0.6 m/s enters it
at 3.3 s and holds it at 4.3 s: a match that ends in seconds of the wall's time.
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import zmq

from rtb.core.agents import Agent
from rtb.core.bridge import free_endpoint, serve_episode
from rtb.core.bridge_client import BridgeClient
from rtb.core.case import load_case
from rtb.core.runner import run_match
from rtb.fake.plant import KinematicPlant

FIX = Path(__file__).parent / "fixtures"
START = {"a": (0.0, -1.0), "b": (0.0, 1.0)}  # each side's start, in its own lane

pytestmark = pytest.mark.xdist_group("realtime")


def _near(tmp_path: Path, limit_s: float = 10.0):
    """v01 with its finish 2 m from the start line, and the limit `limit_s`."""
    lanes = (FIX / "lanes.yaml").read_text(encoding="utf-8")
    (tmp_path / "lanes.yaml").write_text(lanes.replace("finish: {min: [11, -2]", "finish: {min: [2, -2]"),
                                         encoding="utf-8")
    text = (FIX / "v01.yaml").read_text(encoding="utf-8")
    (tmp_path / "v01.yaml").write_text(text.replace("world: tests/fixtures/lanes.yaml",
                                                    f"world: {tmp_path / 'lanes.yaml'}"), encoding="utf-8")
    return load_case(tmp_path / "v01.yaml").model_copy(update={"limit_s": limit_s})


def _serve(case, out_dir: Path | None = None, **kw):
    """Serve the match in a thread: (its endpoints by side, the thread, the dict that receives the record)."""
    endpoints, out, ready = {"a": free_endpoint(), "b": free_endpoint()}, {}, threading.Event()
    server = threading.Thread(target=lambda: out.update(serve_episode(
        KinematicPlant(), case, 0, endpoint=endpoints, out_dir=out_dir, on_ready=ready.set, **kw)))
    server.start()
    assert ready.wait(30)
    return endpoints, server, out


def _rows(out_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (out_dir / "world" / "commands.jsonl").read_text().splitlines()]


@pytest.mark.contract
@pytest.mark.parametrize("players", [("lead",), ("lead", "wing_2")])
def test_roster_channels_control_only_their_named_side_while_the_script_keeps_moving(tmp_path, players):
    from test_task_channel import Served

    case = tmp_path / "roster.yaml"
    case.write_text(json.dumps({
        "id": "roster", "engine": "fake", "world": str(FIX / "lanes.yaml"),
        "say": "Go to the finish.", "category": ["go"], "limit_s": 8, "hold_s": 0.1,
        "seeds": {"dev": [0]}, "success": {"inside": {"entity": "lead", "region": "finish"}},
        "roster": [{"id": "guide", "robot": "point", "role": "scripted", "spawn": "start_b",
                    "script": {"goal": "goal_b"}},
                   *({"id": e, "robot": "point", "spawn": "start_a" if e == "lead" else "start"} for e in players)]
    }))
    args = [arg for e in reversed(players)
            for arg in ("--tasks", f"{e}=box-{e}/tasks", "--endpoint", f"{e}=ipc://world/{e}")]
    with Served(tmp_path, case, "--sealed", "--first-request-timeout", "15", "--linger", "0", *args) as world:
        saved = tmp_path / "out" / "world"
        ready = json.loads((saved / "ready.json").read_text())
        assert set(ready["tasks"]) == set(ready["ready"]) == set(players)
        for i, entity in enumerate(players):
            sock = f"box-{entity}/tasks"
            code, status, _ = world.task("status", sock=sock)
            assert code == 0 and not status["over"] and set(status) == {"over", "t", "limit_s"}
            assert world.task("usage", f"tokens_in={7 + i}", sock=sock)[0] == 0
            assert world.task("close", "1", sock=sock)[0] == 0
        result = world.result()
    assert set(result["sides"]) == set(players)
    assert "client_connected" not in result and "client_closed_t" not in result
    for i, entity in enumerate(players):
        side = result["sides"][entity]
        assert side["client_connected"] and side["client_closed_t"] is not None
        assert side["cost"]["tokens_in"] == 7 + i and side["commands_sent"] == 0
    poses = [json.loads(line)["pos"] for line in (saved / "trace.jsonl").read_text().splitlines()]
    assert poses[-1]["guide"][0] > poses[0]["guide"][0] + 0.4
    assert all(poses[-1][e] == poses[0][e] for e in players)


@pytest.mark.contract
def test_a_client_on_one_sides_endpoint_can_neither_command_the_others_robot_nor_close_for_it(tmp_path):
    """Everything a client sends on its endpoint, whatever names the other side's robot (a `robot`, `entity` or `side`
    field on the request or in the command), is its own side's: it moves its own robot, its close ends its own part
    alone, and its usage is its own. The other side plays on, unmoved by it, and wins. Both clients name the other's
    robot: a's observes, commands, reports usage and closes; b's observes and commands, and wins."""
    me, other = "a", "b"
    endpoints, server, out = _serve(_near(tmp_path), out_dir=tmp_path / "run", linger_s=1.0)
    mine, theirs = BridgeClient(endpoints[me]), BridgeClient(endpoints[other])
    named, names_me = {"robot": other, "entity": other, "side": other}, {"robot": me, "entity": me, "side": me}
    try:
        assert mine.ask("observe", **named)["pose"][:2] == pytest.approx(START[me])  # its own robot's observation
        assert theirs.ask("observe", **names_me)["pose"][:2] == pytest.approx(START[other])
        assert mine.ask("usage", **named, tokens_in=999)["ok"] is False  # no field names a side: refused, not theirs
        assert mine.usage(tokens_in=5)["ok"]
        assert mine.ask("command", **named, cmd={"verb": "move_to_point", "x": 1.0, "y": 0.0, **named})["ok"]
        assert mine.ask("close", **named)["ok"]  # its own close, whatever it names
        assert mine.ask("status", **named)["over"] is True
        assert theirs.ask("status", **names_me)["over"] is False  # the other side's part goes on
        refused = mine.command(verb="move_to_point", x=1.0, y=START[other][1])
        assert refused["ok"] is False and "by its close" in refused["reason"]
        assert theirs.ask("command", **names_me, cmd={"verb": "move_to_point", "x": 3.0, "y": START[other][1],
                                                      **names_me})["ok"]
        while not theirs.status()["over"]:
            time.sleep(0.02)
        assert mine.observe()["pose"][:2] == pytest.approx([1.0, 0.0], abs=1e-6)  # where its own command sent it
        x, y = theirs.observe()["pose"][:2]  # in the finish, on its way to where its own client sent it
        assert 2.0 < x < 3.0 and y == pytest.approx(START[other][1], abs=1e-6)
        assert theirs.close()["ok"] is False  # the match is over: the decision ended its part
    finally:
        mine.disconnect()
        theirs.disconnect()
    server.join(timeout=15)
    assert not server.is_alive()

    assert (out["outcome"], out["decided_by"], out["ended_by"]) == (other, "first_success", "decision")
    assert out["decided_t"] == pytest.approx(2 / 0.6 + 1.0, abs=0.1)  # into the finish 2 m on, and held 1 s
    sm, so = out["sides"][me], out["sides"][other]
    assert sm["client_closed_t"] is not None and sm["claim"]["verified"] is False and not sm["success"]
    assert so["client_closed_t"] is None and so["success"] and so["claim"] is None
    assert sm["cost"]["tokens_in"] == 5 and so["cost"]["tokens_in"] is None  # each side's cost is its own client's
    assert sm["client_connected"] and so["client_connected"]
    rows = _rows(tmp_path / "run")
    assert [(r["robot"], r["cmd"]["x"]) for r in rows] == [(me, 1.0), (other, 3.0)]  # refused after the close: unlogged
    assert (sm["commands_sent"], so["commands_sent"]) == (1, 1)


class Go(Agent):
    """Sends one command at the first tick, `move_to_point` to (x, y), and nothing after."""

    name = "go"

    def __init__(self, x: float, y: float):
        self.x, self.y = x, y

    def reset(self, case, world, obs):
        self.sent = False

    def act(self, obs, truth=None):
        sent, self.sent = self.sent, True
        return [] if sent else [{"verb": "move_to_point", "x": self.x, "y": self.y}]


# what differs between two runs of one match by right: who drove it and on what clock, what they spent, and the run's
# own facts (when it was built, where, from which tree)
OF_THE_RUN = {"agent", "clock", "cost", "build_s", "platform", "tree_fingerprint", "machine"}


def _of_the_match(record: dict) -> dict:
    """The record without what is the run's (`OF_THE_RUN`) or a client's (`client_*`)."""
    def keep(result: dict) -> dict:
        return {k: v for k, v in result.items() if k not in OF_THE_RUN and not k.startswith("client_")}

    return {**keep(record), "sides": {e: keep(side) for e, side in record["sides"].items()}}


def test_a_match_played_by_two_clients_on_two_endpoints_gives_the_record_run_match_gives(tmp_path):
    """Two clients, each sending its one command on its own endpoint before the first tick, and the same two drivers in
    process (`run_match`): one record, the same commands logged at the same ticks. A tick of 0.5 s gives the clients'
    commands a pass that long to arrive in before the world moves."""
    case, dt = _near(tmp_path), 0.5
    moves = {"a": (3.0, -1.0), "b": (1.0, 1.0)}  # a to the finish; b short of it
    endpoints, server, out = _serve(case, out_dir=tmp_path / "bridge", control_dt=dt, linger_s=0.0)

    def go(side: str) -> dict:
        with BridgeClient(endpoints[side]) as client:
            return client.command(verb="move_to_point", x=moves[side][0], y=moves[side][1])

    with ThreadPoolExecutor(2) as both:  # neither waits for the other's reply
        assert all(reply["ok"] for reply in both.map(go, moves))
    server.join(timeout=30)
    assert not server.is_alive()
    served = out  # the bridge's record
    played = run_match(KinematicPlant(), case, 0, Go(*moves["a"]), Go(*moves["b"]), control_dt=dt,
                       out_dir=tmp_path / "match")
    assert (served["outcome"], served["decided_by"]) == ("a", "first_success")
    assert _of_the_match(served) == _of_the_match(played)
    assert _rows(tmp_path / "bridge") == _rows(tmp_path / "match")
    assert {side["clock"]["mode"] for side in served["sides"].values()} == {"realtime"}


@pytest.mark.contract
def test_a_client_hung_up_on_is_its_own_sides_and_the_other_is_served_on(tmp_path):
    """A request of too many frames on side a's endpoint hangs up a's client alone: b's is answered and drives on."""
    from rtb.core import bridge

    endpoints, server, out = _serve(_near(tmp_path, limit_s=3.0), linger_s=0.5)
    attacker = zmq.Context.instance().socket(zmq.DEALER)
    attacker.setsockopt(zmq.LINGER, 0)
    attacker.connect(endpoints["a"])
    b = BridgeClient(endpoints["b"])
    try:
        assert b.status()["over"] is False  # the clock is running
        attacker.send_multipart([b""] + [b'{"op": "status"}'] * (bridge.MAX_REQUEST_FRAMES + 1))
        late = BridgeClient(endpoints["a"], timeout_ms=500)
        with pytest.raises(zmq.Again):
            late.status()
        late.disconnect()
        assert b.command(verb="move_to_point", x=1.0, y=1.0)["ok"]
        assert b.status()["over"] is False
        assert b.close()["ok"]
    finally:
        attacker.close()
    server.join(timeout=15)
    assert not server.is_alive()
    assert "more than 8 frames" in out["sides"]["a"]["client_hung_up"]["why"]
    assert "client_hung_up" not in out["sides"]["b"] and out["sides"]["b"]["client_closed_t"] is not None
    assert out["sides"]["b"]["commands_sent"] == 1


@pytest.mark.parametrize("endpoint, kw, match", [
    ("tcp://127.0.0.1:5555", {}, "an address of its own for each side"),
    ({"a": "tcp://127.0.0.1:5555"}, {}, "an address of its own for each side"),
    ({"a": "tcp://127.0.0.1:5555", "b": "tcp://127.0.0.1:5555"}, {}, "an address of its own for each side"),
    ({"a": "tcp://127.0.0.1:5555", "robot": "tcp://127.0.0.1:5556"}, {}, "an address of its own for each side"),
    ({"a": "tcp://127.0.0.1:5555", "b": "tcp://127.0.0.1:5556"}, {"wire": object()}, "a wire of its own for each"),
    ({"a": "tcp://127.0.0.1:5555", "b": "tcp://127.0.0.1:5556"}, {"wire": {"a": (w := object()), "b": w}},
     "a wire of its own for each"),
])
def test_a_matchs_bridge_takes_an_address_and_a_wire_of_its_own_for_each_side(endpoint, kw, match):
    """Before anything is built or bound: one address, a side left out or one address for both is refused, and so is
    one wire for both sides. A sealed match on a wire per side is tests/test_versus_seal.py's."""
    with pytest.raises(ValueError, match=match):
        serve_episode(KinematicPlant(), load_case(FIX / "v01.yaml"), 0, endpoint=endpoint, **kw)
    with pytest.raises(ValueError, match="one address"):
        serve_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, endpoint={"robot": "tcp://127.0.0.1:5555"})


# A lone solver's session, sent all at once before the world starts (a DEALER needn't wait for each reply), so every
# request is answered in the first pass, at t = 0, its tick 1 s long; the fixture checks the exact replies and record.
LONE_REQUESTS = [
    {"op": "hello"}, {"op": "status"}, {"op": "task"}, {"op": "observe", "image": False},
    {"op": "command", "cmd": {"verb": "move_to_point", "x": 1.0, "y": 0.5}},
    {"op": "command", "cmd": {"verb": "grip", "state": "close"}},
    {"op": "command", "robot": "courier", "cmd": {"verb": "stop", "robot": "courier"}},
    {"op": "report", "answer": "kitchen"}, {"op": "usage", "tokens_in": 10, "usd": 0.5}, {"op": "usage", "bogus": 1},
    {"op": "nope"}, {"op": "close"}, {"op": "close"}, {"op": "command", "cmd": {"verb": "stop"}}, {"op": "status"},
]
LONE = FIX / "bridge-lone.json"


def lone_session(out_dir: Path) -> dict:
    """f01 with no movers, served to a client that sends `LONE_REQUESTS`: the replies as sent, the record without what
    is the run's (`OF_THE_RUN`), and the command log, less the `kind` its rows and the `outcome` its claim have since
    had.
    tests/fixtures/bridge-lone.json is what this gave at the commit before matches were served (vs2-base on the branch
    versus-step-2), run on that commit's code."""
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 3.0, "hold_s": 0.5})
    endpoint, out, ready = free_endpoint(), {}, threading.Event()
    server = threading.Thread(target=lambda: out.update(serve_episode(
        KinematicPlant(), case, 0, endpoint=endpoint, out_dir=out_dir, on_ready=ready.set, control_dt=1.0,
        linger_s=0.0)))
    server.start()
    assert ready.wait(30)
    sock = zmq.Context.instance().socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, 10_000)
    sock.connect(endpoint)
    try:
        for request in LONE_REQUESTS:
            sock.send_multipart([b"", json.dumps(request).encode()])
        replies = [sock.recv_multipart()[-1].decode() for _ in LONE_REQUESTS]
    finally:
        sock.close()
    server.join(timeout=30)
    assert not server.is_alive()
    saved = json.loads((out_dir / "world" / "result.json").read_text())
    assert saved.pop("speed_weight") == 0.05  # the saved fixture predates timed scoring
    saved["claim"] = {k: v for k, v in saved["claim"].items() if k != "outcome"}  # its outcome, which it has since had
    return {"replies": replies, "result": [[k, v] for k, v in saved.items() if k not in OF_THE_RUN | {"stl", "metrics", "partial"}],
            "commands": [{k: v for k, v in row.items() if k != "kind"} for row in _rows(out_dir)]}


def test_a_lone_solvers_bridge_matches_the_record_and_replies(tmp_path):
    """The same requests get the same bytes back, and the run the same record, its keys in the same order, and the same
    command log; and a lone solver's address is still the one it was."""
    from rtb.core.bridge_client import DEFAULT_ENDPOINT

    assert lone_session(tmp_path) == json.loads(LONE.read_text(encoding="utf-8"))
    assert DEFAULT_ENDPOINT == "tcp://127.0.0.1:5555"
