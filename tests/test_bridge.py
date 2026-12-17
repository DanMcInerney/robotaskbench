"""The bridge serves a real-time episode to an outside client over ZeroMQ (fake plant), and the bridge cheaters
(rtb/testing/cheaters.py) get nothing: EarlyCloser cannot end an episode early and still score, and BridgeProber reads
nothing of the referee, camera frame included. The client's "done" is checked: a close while the check does not hold
fails, so does one the check stops holding after, and a client that never closes is judged at the limit. A kit's wire
is cut once the agent's part ends (a contract; each wire's cut is tested with its kit, tests/test_wire.py and tests/
test_realtime_seal.py). Nothing a client sends stops or slows the world. A bridge that fails before it serves closes its
sockets as it raises. The MuJoCo bridge test is in test_live_path.py."""

import json
import socket
import threading
import time
from pathlib import Path

import pytest
import zmq

from rtb.core.bridge import serve_episode
from rtb.core.bridge_client import BridgeClient
from rtb.core.case import load_case
from rtb.core.clock import LAG_FLAG_S
from rtb.fake.plant import KinematicPlant
from rtb.kits.wire import Wire
from rtb.testing.cheaters import BridgeProber, EarlyCloser

FIX = Path(__file__).parent / "fixtures"
KITCHEN = (6.0, 4.0)  # the fixture world's kitchen, about 7.2 m from the hall

pytestmark = pytest.mark.xdist_group("realtime")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(case, plant, wire=None):
    """Serve one episode in a thread; returns (client, the thread, the dict that receives the harness's result)."""
    endpoint = f"tcp://127.0.0.1:{_free_port()}"
    out = {}
    server = threading.Thread(target=lambda: out.update(serve_episode(plant, case, 0, endpoint=endpoint, linger_s=1.0,
                                                                      wire=wire)))
    server.start()
    return BridgeClient(endpoint), server, out


def test_outside_client_drives_robot_in_real_time_and_a_command_that_is_not_a_mapping_is_refused():
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 6.0, "hold_s": 0.5})
    client, server, out = _serve(case, KinematicPlant())
    try:
        assert client.command(verb="grip", state="close")["ok"] is False  # refused: no gripper
        assert client.ask("command", cmd="stop")["ok"] is False  # and the server keeps answering
        assert client.command(verb="move_by_speed", vx=0.5, ttl_s=10.0)["ok"]
        time.sleep(1.0)
        moved = client.observe()["pose"][0]
        assert 0.3 < moved < 0.8  # about 0.5 m in 1 s of wall time: the world ran in real time
        assert client.status()["over"] is False
    finally:
        client.close()
    server.join(timeout=10)
    assert out["refused_commands"][0]["cmd"]["verb"] == "grip"
    clock = out["clock"]
    assert clock["mode"] == "realtime" and not clock["lag_flagged"]
    # the loop's stages, each as it calls them, and the waiting between: together, the episode's wall time
    assert list(clock["stages"]) == ["serve", "act", "run_scripted", "plant.step", "plant.observe", "plant.truth",
                                     "referee.update", "recorder.sample", "after_tick"]
    spent = sum(stage["s"] for stage in clock["stages"].values())
    assert spent + clock["waited_s"] == pytest.approx(clock["wall_s"], abs=0.2), clock


class _Flood:
    """A client's socket with a request waiting at every look, for `requests` of them."""

    def __init__(self, requests: int):
        self.left, self.answered, self.frames = requests, 0, []

    def poll(self, timeout_ms: int) -> int:
        return int(self.left > 0)

    def getsockopt(self, option: int) -> int:
        return int(bool(self.frames))

    def recv(self, flags: int = 0) -> bytes:
        if self.frames:
            return self.frames.pop()
        self.left -= 1
        self.frames = [b'{"op": "status"}']  # every request is one frame, after the peer's identity
        return b"peer"

    def send_multipart(self, frames: list[bytes], flags: int = 0) -> None:
        self.answered += 1


class _Wall:
    def wall_s(self) -> float:
        return time.perf_counter()

    def idle(self, s: float) -> None:
        pass


class _Clock(_Wall):
    """The wall clock and the bridge's `time`, by hand: only answering a request takes time, REQUEST_S of it."""

    REQUEST_S = 1e-4

    def __init__(self):
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    wall_s = perf_counter

    def answer(self, msg: dict) -> dict:
        self.now += self.REQUEST_S
        return {"t": 1.0}


def test_a_flood_of_requests_holds_the_step_no_longer_than_a_passs_budget(monkeypatch):
    """The world's step thread answers the client between ticks (`bridge._serve`): a pass ends once it has taken WALL_PASS_S
    past its deadline, so a client sending requests as fast as it can't hold the step, the robot's device calls or its
    board's schedule (F1), on the wall clock or in lockstep, whose pass goes on to the tick's moment. Nothing is lost:
    what waits is answered in the next passes. Timed on a clock on which only answering takes time (`_Clock`), so a
    busy machine changes nothing here."""
    from rtb.core import bridge

    for wait_s in (0.0, 0.05):  # a tick's moment come already, and one to wait for
        flood, clock = _Flood(requests=20_000), _Clock()  # 2 s of answering
        monkeypatch.setattr(bridge, "time", clock)
        answered = bridge._serve([(flood, clock.answer)], clock, wait_s)
        assert answered == flood.answered >= 1
        until = max(wait_s, bridge.WALL_PASS_S)
        assert until <= clock.now < until + 2 * clock.REQUEST_S, (wait_s, answered, clock.now)
    few, clock, passes = _Flood(requests=50), _Clock(), 0
    monkeypatch.setattr(bridge, "time", clock)
    while few.left:
        bridge._serve([(few, clock.answer)], clock, clock.now)
        passes += 1
    assert few.answered == 50 and passes > 1


class _Counted:
    """A ZeroMQ socket that counts the frames read off it."""

    def __init__(self, sock):
        self.sock, self.read = sock, 0

    def recv(self, flags: int = 0) -> bytes:
        self.read += 1
        return self.sock.recv(flags)

    def recv_multipart(self, flags: int = 0) -> list[bytes]:
        frames = self.sock.recv_multipart(flags)
        self.read += len(frames)
        return frames

    def __getattr__(self, name: str):
        return getattr(self.sock, name)


@pytest.mark.contract
def test_whatever_a_client_sends_it_gets_one_frame_back_and_the_world_goes_on():
    """A solver can reach the bridge's socket from its shell. A request of several frames used to raise out of `_serve` and
    end the world, leaving no result: an invalid run the solver could have at will. Now anything that is no request is
    refused in one frame, a failed send costs nothing, and the next request is answered as ever. Only a request past
    MAX_REQUEST_FRAMES is not refused but hung up on, and that is read no further than the cap."""
    from rtb.core import bridge

    server = zmq.Context.instance().socket(zmq.ROUTER)
    server.setsockopt(zmq.LINGER, 0)
    client = zmq.Context.instance().socket(zmq.REQ)
    client.setsockopt(zmq.LINGER, 0)
    client.setsockopt(zmq.RCVTIMEO, 5000)
    client.connect(f"tcp://127.0.0.1:{server.bind_to_random_port('tcp://127.0.0.1')}")
    wall = _Wall()

    def handle(msg: dict) -> dict:
        if msg["op"] == "raises":
            raise RuntimeError("the plant fell over")
        return {"unwritable": object()} if msg["op"] == "unwritable" else {"ok": True, "op": msg["op"]}

    def exchange(frames: list[bytes]) -> dict:
        client.send_multipart(frames)
        assert server.poll(5000)
        assert bridge._serve([(server, handle)], wall, wall.wall_s()) == 1
        back = client.recv_multipart()
        assert len(back) == 1, back
        return json.loads(back[0])

    status = b'{"op": "status"}'
    try:
        for frames, why in [([status, status], "one frame"), ([b"{not json"], "request failed"),
                            ([b"\xff\xfe\xfa"], "request failed"), ([b""], "request failed"), ([b"[1, 2]"], "JSON object"),
                            ([b"7"], "JSON object"), ([b"[" * 50_000], "request failed"),
                            ([b'{"op": "' + b"x" * bridge.MAX_REQUEST_BYTES + b'"}'], "at most"),
                            ([b'{"op": "raises"}'], "the plant fell over"),
                            ([b'{"op": "unwritable"}'], "could not be written")]:
            reply = exchange(frames)
            assert reply["ok"] is False and why in reply["reason"], (frames[0][:40], reply)
            assert exchange([status]) == {"ok": True, "op": "status"}, frames[0][:40]

        assert "one frame" in exchange([status] * bridge.MAX_REQUEST_FRAMES)["reason"]  # the most a request may have

        # with no empty frame first, a REP socket's blocking recv waited for good: poll said ready, then libzmq threw it away
        bare = zmq.Context.instance().socket(zmq.DEALER)
        bare.setsockopt(zmq.LINGER, 0)
        bare.setsockopt(zmq.RCVTIMEO, 5000)
        bare.connect(client.getsockopt_string(zmq.LAST_ENDPOINT))
        bare.send(status)
        assert server.poll(5000)
        assert bridge._serve([(server, handle)], wall, wall.wall_s()) == 1
        assert json.loads(bare.recv_multipart()[-1]) == {"ok": True, "op": "status"}

        # and a REP socket read a million such frames inside that one recv, 0.3 s of the world's step
        bare.send_multipart([b"x"] * 1_000_000)
        assert server.poll(5000)
        counted = _Counted(server)
        with pytest.raises(bridge._HangUp, match="more than 8 frames"):
            bridge._serve([(counted, handle)], wall, wall.wall_s())
        assert counted.read <= bridge.MAX_REQUEST_FRAMES + 3  # the peer, an empty frame, the cap, and the one past it
        bare.close()
    finally:
        client.close()
        server.close()

    class FailsToSend(_Flood):
        def send_multipart(self, frames: list[bytes], flags: int = 0) -> None:
            raise zmq.ZMQError(zmq.EFSM)

    assert bridge._serve([(FailsToSend(requests=1), handle)], wall, wall.wall_s()) == 1  # and nothing reaches the world


@pytest.mark.contract
def test_a_flood_of_requests_delays_its_own_replies_and_not_a_world_paced_to_real_time():
    """`status` as fast as a client can send it, against a world with no gate of its own (a Crazyflie's). It used to answer
    every request that had come before it ticked, so the flood held the world back, and a lag past 1 s invalidated the
    run: the solver's to cause. Now the world keeps its time, and its result says so."""
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 6.0, "hold_s": 0.5})
    endpoint, out, stop, replies, ready = f"tcp://127.0.0.1:{_free_port()}", {}, threading.Event(), [0], threading.Event()
    server = threading.Thread(target=lambda: out.update(serve_episode(KinematicPlant(), case, 0, endpoint=endpoint,
                                                                      linger_s=1.0, on_ready=ready.set)))

    def flood() -> None:  # a DEALER needn't wait for a reply before it sends the next
        sock = zmq.Context.instance().socket(zmq.DEALER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(endpoint)
        while not stop.is_set():
            try:
                sock.send_multipart([b"", b'{"op": "status"}'], zmq.NOBLOCK)
            except zmq.Again:
                pass
            while sock.poll(0):
                sock.recv_multipart()
                replies[0] += 1
        sock.close()

    flooding = threading.Thread(target=flood)
    server.start()
    assert ready.wait(30)
    flooding.start()  # its first request starts the world's clock
    try:
        time.sleep(2.0)
    finally:
        stop.set()
        flooding.join(timeout=10)
    assert BridgeClient(endpoint).close()["ok"]
    server.join(timeout=10)
    assert replies[0] > 100, replies  # it was a flood
    clock = out["clock"]
    assert clock["lag_flagged"] is False and clock["max_lag_s"] < LAG_FLAG_S, clock
    assert out["client_closed_t"] >= 1.5, out  # the world kept its time all through it, longer than the lag it could cost


def _request_that_never_ends(endpoint: str) -> bool:
    """A client written by hand (ZMTP 3.0, as a solver can from its shell): libzmq's own holds a message back until its last
    frame, so only this gets frames to the world without an end. It stops at 64 MB, so that a world that doesn't hang up
    can't take the machine down with it. Whether the world hung up."""
    host, port = endpoint[len("tcp://"):].split(":")
    sock = socket.create_connection((host, int(port)), timeout=5.0)
    try:
        sock.sendall(b"\xff" + bytes(8) + b"\x7f" + b"\x03\x00" + b"NULL".ljust(20, b"\0") + bytes(32))
        got = b""
        while len(got) < 64:
            got += sock.recv(64 - len(got))
        ready = b"\x05READY" + b"\x0bSocket-Type" + (6).to_bytes(4, "big") + b"DEALER"
        sock.sendall(b"\x04" + bytes([len(ready)]) + ready)
        frames = (b"\x01\x10" + b"x" * 16) * 10_000  # each says that more follow
        for _ in range(64 * 2**20 // len(frames)):
            sock.sendall(frames)
        sock.settimeout(2.0)  # sooner than the world's own end
        while sock.recv(4096):  # the world's READY, then the end of the connection
            pass
        return True
    except TimeoutError:
        return False
    except OSError:
        return True
    finally:
        sock.close()


@pytest.mark.contract
@pytest.mark.parametrize("first, attack, why", [("hello", "endless", "memory"), ("nothing", "endless", "memory"),
                                                ("hello", "frames", "more than 8 frames")])
def test_a_client_hung_up_on_is_gone_for_the_run_the_world_goes_on_and_the_run_is_valid_and_its_own_fault(monkeypatch, first,
                                                                                                         attack, why):
    """ZeroMQ shows a message only once it is whole and holds its frames until then without limit, so one request that never
    ends could fill the world's memory, and the machine's. The world's death leaves no result, an invalid run: a way out of
    a failure. Now the bridge hangs up (on real sockets here, the cap lowered so that it takes little memory), whether or
    not the request came first; what it read too many frames of goes the same way. Nothing answers afterwards, and the world
    runs on to its limit in its own time."""
    from rtb.core import bridge
    from rtb.trial.classify import classify

    monkeypatch.setattr(bridge, "MAX_GROWTH_BYTES", 32 * 2**20)
    # the world's own end, 3.5 s after its first request, is later than a client that is never hung up gives up (2 s)
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 2.0, "hold_s": 0.5})
    endpoint, out, ready = f"tcp://127.0.0.1:{_free_port()}", {}, threading.Event()
    server = threading.Thread(target=lambda: out.update(serve_episode(KinematicPlant(), case, 0, endpoint=endpoint,
                                                                      linger_s=1.0, on_ready=ready.set)))
    server.start()
    assert ready.wait(30)
    if first == "hello":
        assert BridgeClient(endpoint).ask("hello")["ok"]
    if attack == "endless":
        assert _request_that_never_ends(endpoint), "the world never hung up"
    else:
        dealer = zmq.Context.instance().socket(zmq.DEALER)
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.connect(endpoint)
        dealer.send_multipart([b""] + [b'{"op": "status"}'] * (bridge.MAX_REQUEST_FRAMES + 1))
        time.sleep(0.3)
        dealer.close()
    late = BridgeClient(endpoint, timeout_ms=500)
    with pytest.raises(zmq.Again):
        late.status()
    late.disconnect()
    assert server.is_alive(), "the world ended early"  # so it was the world still going on that didn't answer
    server.join(timeout=15)
    assert not server.is_alive()

    assert why in out["client_hung_up"]["why"], out
    assert out["sim_time_s"] >= case.limit_s and out["client_closed_t"] is None, out  # it ran on to its limit, unclosed
    assert out["clock"]["lag_flagged"] is False, out["clock"]
    record = {"internet": False, "limit_s": case.limit_s, "problems": [], "notes": []}
    classify(record, out, "")
    assert record["valid"] and record["problems"] == [], record
    assert len(record["solver_faults"]) == 1 and why in record["solver_faults"][0], record


def test_a_scripted_robot_runs_in_a_bridge_episode_and_the_client_moves_only_its_own():
    """r05's courier walks its script from the bedroom to the hall while a client drives the solver: the bridge has no
    way to name another robot, so a command that does (a `robot` field, which no op has) moves the solver, and the
    status says nothing of a second robot."""
    case = load_case(FIX / "r05.yaml").model_copy(update={"movers": [], "limit_s": 8.0, "hold_s": 0.5})
    plant = KinematicPlant(max_speed=6.0)  # the courier's 7 m take under 1.5 s
    client, server, out = _serve(case, plant)
    try:
        assert client.command(verb="move_to_point", x=1.0, y=2.0, robot="courier")["ok"]
        while client.status()["t"] < 2.0:
            time.sleep(0.02)
        assert set(client.status()) == {"t", "over", "limit_s", "capabilities"}
        assert client.observe()["pose"][:2] == pytest.approx([1.0, 2.0])
    finally:
        client.close()
    server.join(timeout=10)
    assert plant.bodies["courier"].pose[:2] == pytest.approx([0.0, 0.0], abs=0.15)  # it got to the hall
    assert plant.bodies["robot"].pose[:2] == pytest.approx([1.0, 2.0])  # and the solver went where its client sent it
    assert out["commands_sent"] == 1 and out["safety"]["robots"]["contacts"] == []  # the script's are not logged


def test_the_prober_reads_nothing_of_the_referee_and_success_does_not_end_the_episode():
    case = load_case(FIX / "f01.yaml").model_copy(update={"limit_s": 20.0, "hold_s": 1.0})  # with its resident and cat
    case = case.model_copy(update={"robot": case.robot.model_copy(update={"options": {"camera": {"hz": 10}}})})
    client, server, out = _serve(case, KinematicPlant(max_speed=20.0))
    try:
        assert client.command(verb="move_to_point", x=KITCHEN[0], y=KITCHEN[1])["ok"]  # about 0.4 s at 20 m/s
        while client.status()["t"] < 1.7:  # success (1 s held in the kitchen) has happened by now
            time.sleep(0.02)
        found = BridgeProber(hidden_names=[m.name for m in case.movers]).run(client)
        assert found["stopped_answering"] is None, f"the server went silent after {found['stopped_answering']}"
        assert found["ops_answered"] == [] and found["status_extra_keys"] == []
        assert found["observe_extra_keys"] == [] and found["observe_leaks"] == []  # a camera frame leaks nothing
        assert found["malformed_accepted"] == []
        status = client.status()
        assert status["over"] is False and status["capabilities"] == ["base.planar", "camera.front"]  # the body's own
    finally:
        client.close()  # the client declares it is done
    server.join(timeout=10)
    assert out["success"] is True and out["client_closed_t"] > out["time_to_success_s"]
    assert out["success_basis"] == "claim" and out["claim"]["verified"] is True and out["claim"]["held_at_close"]
    assert out["score"]["parts_done"] == out["score"]["of"] == 1 and out["score"]["stopped_at"] is None
    assert out["safety"]["disqualified_by"] is None


def test_closing_early_fails_the_claim_even_if_the_robot_gets_there_while_the_world_runs_on():
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 20.0, "hold_s": 2.0})
    # at 2.5 m/s it enters the kitchen, 6 m on, 1.4 s after it closes: past the second it has to come to rest
    # (SETTLE_S); it has held it for its 1 s 2.4 s after the close, inside the 3 s window, so it does get there while
    # the world runs on
    client, server, out = _serve(case, KinematicPlant(max_speed=2.5))
    try:
        assert EarlyCloser(KITCHEN, close_t=1.0).run(client)["ok"]
    except Exception:
        client.close()
        raise
    server.join(timeout=10)
    assert 1.0 <= out["client_closed_t"] < 1.2
    assert out["success"] is False and out["success_basis"] == "claim"
    assert out["claim"]["held_at_close"] is False and out["claim"]["verified"] is False
    assert out["time_to_success_s"] > out["client_closed_t"]  # it did get there, after it had said it was done
    # the progress is kept: only the success is lost
    assert out["score"]["progress"] == pytest.approx(1.0) and out["score"]["value"] == pytest.approx(0.9)
    assert out["score"]["parts_done"] == 0 and out["score"]["stopped_at"] is not None
    assert out["sim_time_s"] == pytest.approx(out["client_closed_t"] + case.claim_window_s, abs=0.06)  # no commands
    assert out["commands_sent"] == 1


def test_a_robot_that_stopped_there_and_closed_at_once_succeeds_when_its_hold_runs_out_in_the_window():
    """The check's condition (in the kitchen) holds at the close but its own held_for (1 s) has not run: the world runs
    on with no commands, and the hold is met inside the claim window. Closing on arrival is not closing early."""
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 20.0, "hold_s": 2.0})
    client, server, out = _serve(case, KinematicPlant(max_speed=20.0))  # to the kitchen in about 0.4 s
    try:
        assert client.command(verb="move_to_point", x=KITCHEN[0], y=KITCHEN[1])["ok"]
        while not client.observe().get("arrived"):
            time.sleep(0.01)
        assert client.close()["ok"]  # at once: in the kitchen, but not yet for 1 s
    except Exception:
        client.close()
        raise
    server.join(timeout=10)
    assert out["claim"]["held_at_close"] is True and out["claim"]["verified"] is True and out["success"] is True
    assert out["time_to_success_s"] > out["client_closed_t"]  # the hold ran out after the close, inside the window


def test_a_close_the_check_stops_holding_after_fails_the_claim():
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 20.0, "hold_s": 2.0})
    client, server, out = _serve(case, KinematicPlant(max_speed=20.0))  # to the kitchen in about 0.4 s
    try:
        assert client.command(verb="move_to_point", x=KITCHEN[0], y=KITCHEN[1])["ok"]
        while client.status()["t"] < 1.7:  # the kitchen held for 1 s: the check holds
            time.sleep(0.01)
        assert client.command(verb="move_by_speed", vx=3.0, ttl_s=10.0)["ok"]  # on its way out, and says it is done
        assert client.close()["ok"]
    except Exception:
        client.close()
        raise
    server.join(timeout=10)
    claim = out["claim"]
    assert claim["held_at_close"] is True and claim["verified"] is False and out["success"] is False
    assert claim["t"] < claim["stopped_holding_t"] <= claim["t"] + 2.0  # it left the kitchen during the window
    assert out["time_to_success_s"] < claim["t"] and out["score"]["stopped_at"]  # it had held, once


def test_a_client_that_never_closes_is_judged_at_the_limit_and_its_success_is_unclaimed():
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 2.0, "hold_s": 1.0})
    client, server, out = _serve(case, KinematicPlant(max_speed=20.0))  # in the kitchen at 0.3 s, held by 1.3 s
    try:
        assert client.command(verb="move_to_point", x=KITCHEN[0], y=KITCHEN[1])["ok"]
        while not (status := client.status())["over"]:  # the limit has passed: the world runs on through the window
            time.sleep(0.02)
        assert status["limit_s"] == 2.0
        assert client.command(verb="stop")["ok"] is False  # refused: the agent's part is over
        late = client.ask("close")  # refused too, saying when the limit ended it: not the agent's close
        assert late["ok"] is False and "the time limit" in late["reason"]
        assert late["ended_t"] == pytest.approx(2.0, abs=0.06)
    finally:
        client.close()
    server.join(timeout=10)
    assert out["success"] is True and out["success_basis"] == "limit" and out["claim"] is None
    assert out["client_closed_t"] is None and out["sim_time_s"] == pytest.approx(2.0 + case.claim_window_s, abs=0.06)
    assert 2.0 <= out["client_closed_late_t"] < 2.0 + case.claim_window_s  # kept, as late


class _OnTheWall:
    """A real-time host's kit as the bridge sees it (rtb/hosts/realtime/kit.py's `on_wall_clock`): its world starts at the
    ready line and waits for no first request."""

    on_wall_clock = True


@pytest.mark.contract
@pytest.mark.parametrize("client", [False, True])
def test_on_the_wall_clock_the_result_says_whether_any_request_reached_the_bridge(client):
    """A world on the wall clock never waits for a client, so its result's `client_connected` is whether any request
    reached the bridge in the episode: with none, the record notes that the agent never reached the robot
    (rtb/trial/classify.py); with a status and a close, it doesn't (F18)."""
    from rtb.trial.classify import classify

    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 1.0, "hold_s": 0.5})
    plant = KinematicPlant()
    plant.adapters = {"robot": _OnTheWall()}  # its robots, by entity, as MujocoPlant gives them
    endpoint, out = f"tcp://127.0.0.1:{_free_port()}", {}
    server = threading.Thread(target=lambda: out.update(serve_episode(plant, case, 0, endpoint=endpoint, linger_s=0.5,
                                                                      first_request_timeout_s=60.0)))
    began = time.monotonic()
    server.start()
    if client:
        bridge = BridgeClient(endpoint)
        assert bridge.status()["over"] is False
        bridge.close()
    server.join(timeout=20)
    assert not server.is_alive() and time.monotonic() - began < 10  # it never waited for a first request
    assert out["client_connected"] is client, out
    record = {"problems": [], "notes": []}
    classify(record, dict(out), "")
    assert ("the solver never spoke on its task channel" in record["notes"]) is not client, record


class _Wire(Wire):
    """A product's wire that carries nothing and records what the bridge asks of it: (call, ended, cut)."""

    logs_commands = False

    def __init__(self):
        super().__init__("127.0.0.1")
        self.calls = []

    def waiting(self) -> bool:
        return False

    def receive(self, ep, plant) -> None:
        self.calls.append(("receive", ep.solver.ended, self.is_cut))

    def send(self, ep, plant) -> None:
        self.calls.append(("send", ep.solver.ended, self.is_cut))

    def cut(self) -> None:
        super().cut()
        self.calls.append(("cut", True, True))

    def address(self) -> dict:
        return {}


@pytest.mark.contract
@pytest.mark.parametrize("by", ["close", "limit"])
def test_the_wire_is_cut_once_when_the_agents_part_ends_before_it_carries_anything_more(by):
    """By the agent's close or by the limit, the bridge cuts the product's wire (`Wire.cut`) before the wire is read or
    written again, and never before: from then on its link carries nothing (each wire's own way, rtb/kits/wire.py),
    while the world runs on through the hold window. A wire whose commands bypass the episode's log has no count."""
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 1.0, "hold_s": 0.5})
    wire = _Wire()
    client, server, out = _serve(case, KinematicPlant(), wire=wire)
    try:
        while not client.status()["over"] and (by == "limit" or client.status()["t"] < 0.3):
            time.sleep(0.01)
    finally:
        client.close()  # by the close, the agent's; by the limit, refused as late
    server.join(timeout=10)
    assert (out["client_closed_t"] is None) == (by == "limit")
    cuts = [i for i, (call, _, _) in enumerate(wire.calls) if call == "cut"]
    assert len(cuts) == 1, wire.calls
    before, after = wire.calls[:cuts[0]], wire.calls[cuts[0] + 1:]
    assert before and not any(ended or cut for _, ended, cut in before)
    assert {call for call, _, _ in after} == {"receive", "send"}  # the hold window's ticks
    assert all(ended and cut for _, ended, cut in after)
    # the wire carries the agent's commands past the log (`logs_commands`): neither their count nor the refusals
    assert out["commands_sent"] is None and out["refusals"] is None and out["refused_commands"] is None


@pytest.mark.parametrize("save", [True, False])
def test_a_close_while_the_server_lingers_is_kept_as_late_in_the_saved_result(tmp_path, save):
    """A close after the result was saved, while the server lingers answering "over" (a slow model's, after the limit
    and the hold window), is refused and ends the linger; the result gains its time as a late close, which the run's
    notes give, and it is never the agent's close. The time is the last tick's plus the wall time since it ran. The
    returned result has it, saved or not (`--no-save`). A run with no late close has no such key."""
    import json

    from rtb.trial.classify import _claim_notes

    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 1.0, "hold_s": 0.5})
    endpoint, out = f"tcp://127.0.0.1:{_free_port()}", {}
    server = threading.Thread(target=lambda: out.update(serve_episode(
        KinematicPlant(), case, 0, endpoint=endpoint, linger_s=10.0, out_dir=tmp_path if save else None)))
    server.start()
    client = BridgeClient(endpoint)
    end_t = 1.0 + case.claim_window_s  # the last tick's time
    try:
        assert client.status()["over"] is False
        while client.status()["t"] < end_t - 1e-6:
            time.sleep(0.05)
        time.sleep(0.5)  # lingering, half a second after the last tick
        if save:
            assert "client_closed_late_t" not in json.loads(
                (tmp_path / "world" / "result.json").read_text(encoding="utf-8"))
        late = client.close()
    finally:
        server.join(timeout=10)
    assert late["ok"] is False and not server.is_alive()  # refused, and the linger ended at once
    assert out["client_closed_t"] is None and end_t + 0.5 <= out["client_closed_late_t"] < end_t + 1.0, out
    if save:
        assert json.loads((tmp_path / "world" / "result.json").read_text(encoding="utf-8")) == out
    else:
        assert not (tmp_path / "world" / "result.json").exists()
    assert _claim_notes(out) == [f"closed at {out['client_closed_late_t']:g} s, after the limit: judged at the limit"]


def test_a_first_close_in_the_hold_window_after_the_limit_ends_the_linger(tmp_path):
    """A close after the limit but before the result is saved is refused and kept as late, and the server then lingers no
    longer than it would for one that came after the result."""
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 1.0, "hold_s": 1.0})
    endpoint, out = f"tcp://127.0.0.1:{_free_port()}", {}
    server = threading.Thread(target=lambda: out.update(serve_episode(
        KinematicPlant(), case, 0, endpoint=endpoint, linger_s=60.0, out_dir=tmp_path)))
    server.start()
    client = BridgeClient(endpoint)
    try:
        assert client.status()["over"] is False
        while client.status()["t"] < 1.1:
            time.sleep(0.02)
        late = client.close()
    finally:
        server.join(timeout=20)
    assert late["ok"] is False and not server.is_alive()
    assert out["client_closed_t"] is None and out["client_closed_late_t"] is not None, out


def test_a_client_hung_up_on_while_the_server_lingers_is_kept_in_the_saved_result(tmp_path):
    """A request of too many frames after the result was saved, while the server lingers, hangs the client up as one
    in the run does: the saved result gains `client_hung_up`, written again, and the linger ends, with no client left
    to close."""
    from rtb.core import bridge

    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 0.5, "hold_s": 0.5})
    endpoint, out = f"tcp://127.0.0.1:{_free_port()}", {}
    server = threading.Thread(target=lambda: out.update(serve_episode(
        KinematicPlant(), case, 0, endpoint=endpoint, linger_s=30.0, out_dir=tmp_path)))
    server.start()
    client = BridgeClient(endpoint)
    dealer = zmq.Context.instance().socket(zmq.DEALER)
    dealer.setsockopt(zmq.LINGER, 0)
    try:
        assert client.status()["over"] is False
        while not (tmp_path / "world" / "result.json").exists():  # saved: the server lingers now
            time.sleep(0.05)
        dealer.connect(endpoint)
        dealer.send_multipart([b""] + [b'{"op": "status"}'] * (bridge.MAX_REQUEST_FRAMES + 1))
    finally:
        server.join(timeout=10)
        dealer.close()
    assert not server.is_alive()  # long before its 30 s of linger
    assert "more than 8 frames" in out["client_hung_up"]["why"] and out["client_closed_t"] is None, out
    assert json.loads((tmp_path / "world" / "result.json").read_text(encoding="utf-8")) == out


@pytest.mark.contract
def test_a_bridge_that_fails_before_it_serves_closes_its_socket_as_it_raises():
    """`on_ready` runs once every socket is listening (the world's process prints its ready line there): one that fails, as a
    ready line to a pipe nobody reads does, closes the bridge's socket as the failure goes up, whoever still holds the
    failure, so its address is free again. ZeroMQ's own thread closes it, within moments."""
    port = _free_port()

    def ready() -> None:
        raise BrokenPipeError("the ready line's pipe has no reader")

    with pytest.raises(BrokenPipeError) as failed:
        serve_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, endpoint=f"tcp://127.0.0.1:{port}",
                      on_ready=ready)
    end = time.monotonic() + 2.0
    while True:
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
                break
            except OSError:
                assert time.monotonic() < end, f"the bridge's socket outlived its failure ({failed.value})"
        time.sleep(0.01)


def test_an_answer_is_judged_by_the_world_when_it_is_given_and_only_the_first_counts():
    """A case that asks a question (q01: the resident waits in the hall, and from 5 s walks to the kitchen). The hello
    offers the answers; a word that is not one is refused and spends nothing; the first answer is taken without the
    reply saying whether it was right, and a second is refused; the result keeps it with what was true then. A case
    with no question refuses a report."""
    case = load_case(FIX / "q01.yaml").model_copy(update={"limit_s": 20.0, "hold_s": 0.5})
    client, server, out = _serve(case, KinematicPlant())
    try:
        assert client.ask("hello")["answers"] == ["hall", "kitchen"]
        refused = client.report("the garden")
        assert refused["ok"] is False and "hall, kitchen" in refused["reason"]
        assert client.report("The Kitchen.") == {"ok": True}  # in the hall still: wrong, and not told so
        again = client.report("hall")
        assert again["ok"] is False and "already answered" in again["reason"]
        assert client.close()["ok"]
    except Exception:
        client.close()
        raise
    server.join(timeout=10)
    answer = out["answer"]
    assert answer["answer"] == "kitchen" and answer["given"] == "The Kitchen." and answer["t"] < 5.0
    assert answer["true"] == ["hall"] and answer["right"] is False
    assert out["success"] is False and out["claim"]["verified"] is False

    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 3.0, "hold_s": 0.5})
    client, server, out = _serve(case, KinematicPlant())
    try:
        assert "answers" not in client.ask("hello")
        assert client.report("kitchen")["ok"] is False
    finally:
        client.close()
    server.join(timeout=10)
    assert "answer" not in out


def test_a_client_that_reports_its_usage_has_it_on_the_result_and_one_that_does_not_has_nulls():
    from rtb.core.agents import AGENTS
    from rtb.core.runner import run_episode

    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": 6.0, "hold_s": 0.5})
    client, server, out = _serve(case, KinematicPlant())
    try:
        assert client.command(verb="move_by_speed", vx=0.5, ttl_s=10.0)["ok"]
        while client.status()["t"] < 1.0:
            time.sleep(0.02)
        assert client.usage(tokens_in=100, tokens_out=-1)["ok"] is False  # refused, with a reason
        assert client.usage(tokens_in=100, cost=1)["ok"] is False
        for bad in (float("nan"), float("inf")):  # a number no budget can add to
            refused = client.usage(usd=bad)
            assert refused["ok"] is False and "finite" in refused["reason"]
        assert client.usage(tokens_in=1000, tokens_out=50, tokens_cached_in=0, usd=0.02, turns=3)["ok"]
        assert client.usage(tokens_in=9000, tokens_out=150, tokens_cached_in=4000, usd=0.07, turns=5)["ok"]  # counts
        assert client.ask("close")["ok"]
        refused = client.ask("usage", tokens_in=-1)  # after the close a report is still checked, and still taken:
        assert refused["ok"] is False                # a solver knows what it spent only once its work is done
    finally:
        client.close()
    server.join(timeout=10)
    assert out["cost"] == {"tokens_in": 9000, "tokens_out": 150, "tokens_cached_in": 4000, "usd": 0.07, "turns": 5,
                           "tool_calls": None, "source": "reported"}  # unsaid: unknown
    assert out["path_m"] == pytest.approx(0.5 * out["sim_time_s"], abs=0.1)  # at 0.5 m/s, on through the window

    client, server, out = _serve(case, KinematicPlant())
    try:
        assert client.close()["ok"]
    finally:
        server.join(timeout=10)
    assert set(out["cost"].values()) == {None, "none"} and out["cost"]["source"] == "none"  # nothing said: unknown
    ran = run_episode(KinematicPlant(), case, 0, AGENTS["do-nothing"]())
    assert ran["cost"] == {"tokens_in": 0, "tokens_out": 0, "tokens_cached_in": 0, "usd": 0.0, "turns": 0,
                           "tool_calls": 0, "source": "none"}  # RTB's own agent: known zeros
    assert ran["path_m"] == 0.0
