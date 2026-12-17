"""LeKiwi's link for `rtb dev record` and `rtb dev conform`: LeRobot's ZeroMQ host protocol, v0.6.1 (its facts are in
rtb/robots/lekiwi/wire.py; this module reaches the host only through its ports, actions on 5555 and observations on
5556, so it records LeRobot's own host as it records RTB's).

**Recorded** by a relay on the host's ports: LeRobot's `LeKiwiClient` connects to the relay at `listen` (its
`remote_ip`), whose PULL on 5555 takes each action and whose PUSH on 5556 (a send queue of 2, as the host's) hands on
each observation, dropping one the SDK cannot take, as the host does. The relay connects to the robot's host only once
the SDK has connected (or sent), so a host whose clock starts at its first client (RTB's) starts it then; that moment
is the recording's `connect`. Every action and every observation the host sends is logged.

Channels: `connect` (the SDK connected; no payload), `actions` (the JSON text), `observations` (the JSON header, and
each camera's JPEG by its size).

**Compared:** LeKiwi answers no action, so there are no replies. The observations' rate, when they began (the first
comes at `connect`), and their form: the header's keys in order with their values' types, `_cams`, and each picture's
width and height. And what each command did (`effects`): for each run of the same action (LeRobot's loop sends one
again and again), which reported values moved beyond noise (`MOVED`) by the next action, and which way, and what the
silence after the last did (the host's watchdog stops the base). So a host that drops what RTB applies, or applies
what RTB drops (an unknown joint, a gripper past 100, a speed past the kit's), differs. A run the recording ends
inside (a recording cut short, as the tests cut RTB's own at 5 s) is not judged: what shows of it by then is where the
host's loop fell, not what the robot does (`effects`).
"""

from __future__ import annotations

import bisect
import io
import json
import threading
import time
from dataclasses import dataclass

import zmq

from ..robots.lekiwi.wire import CMD_PORT, OBS_PORT
from ..moves import no_move, refused
from .protocol import Role
from .recording import ROBOT, SDK, Packet, Writer, payload

# How far a reported value must move in a command's time to count as moved, RTB's assumption until a LeKiwi is
# recorded: a joint 2.5 degrees and the gripper 2.5 (of 100), half the interface script's smallest move and above a
# gripper's settling (RTB's overshoots by 1.3), and the base 0.03 m/s and 5 degrees a second, where RTB's noise at rest
# is 0.0003 m/s and 0.5 degrees a second.
MOVED = {"x.vel": 0.03, "y.vel": 0.03, "theta.vel": 5.0}
MOVED_POS = 2.5
RECORDED_AT = "a ZeroMQ relay on the host's ports (actions 5555, observations 5556)"
STEP_S = 0.05  # serve_episode's control_dt: LeKiwi as it was served for a replay, before the real-time host


def _picture(jpeg: bytes) -> tuple[int, int, int]:
    """(width, height, bytes) of a JPEG, from its header; (0, 0, 0) for the empty frame of a failed encode."""
    if not jpeg:
        return 0, 0, 0
    from PIL import Image

    return (*Image.open(io.BytesIO(jpeg)).size, len(jpeg))


def form(p: Packet) -> str:
    header = json.loads(p.text)
    cams = header.pop("_cams", None)
    keys = ", ".join(f"{k}: {type(v).__name__}" for k, v in header.items())
    return f"{{{keys}}} _cams {cams} pictures {[f'{w}x{h}' for w, h, _ in p.pictures]}"


def effects(packets: list[Packet]) -> list[tuple[str, str, bool]]:
    """What each command did to the reported state: (a label, the values that moved and which way, "x.vel+ y.vel-",
    or "nothing", and whether the packets hold its whole window), for each run of the same action and for the silence
    after the last.

    A run's window ends at the next run, and the last run's a step of its own pace after its last action. Packets that
    stop before then (a recording cut mid-run) do not hold it: the host takes an action at its next 30 Hz loop and
    shows it in the loop after, so a few tens of milliseconds show one loop of motion or none, by where the loops fell
    on the wall clock, and the one loop is 6 or 7 of the arm's 5 ms physics steps (a 5-degree move shows 2.3 or 3.0
    degrees, either side of `MOVED_POS`)."""
    observed = [(p.t, json.loads(p.text)) for p in packets if p.ch == "observations" and p.text]
    times = [t for t, _ in observed]

    def state(t: float) -> dict | None:  # the last observation before t
        n = bisect.bisect_left(times, t)
        return observed[n - 1][1] if n else None

    runs: list[list[Packet]] = []
    for p in packets:
        if p.to == ROBOT and p.ch == "actions":
            if runs and runs[-1][-1].text == p.text and runs[-1][-1].data == p.data:
                runs[-1].append(p)
            else:
                runs.append([p])
    windows = []
    for n, run in enumerate(runs):
        step = run[-1].t - run[-2].t if len(run) > 1 else 0.1
        end = runs[n + 1][0].t if n + 1 < len(runs) else run[-1].t + step
        text = run[0].text if run[0].text is not None else (run[0].data or b"").hex()
        windows.append((f"action {text[:70]!r} (#{n + 1}, at {run[0].t:.2f} s)", run[0].t, end,
                        end <= packets[-1].t))
    if windows and packets and packets[-1].t > windows[-1][2] + 0.3:
        windows.append((f"the silence after the last action (at {windows[-1][2]:.2f} s)", windows[-1][2],
                        packets[-1].t + 1e-6, True))
    out = []
    for label, start, end, whole in windows:
        before, after = state(start), state(end)
        moved = []
        for key, value in (after or {}).items():
            was = (before or {}).get(key)
            if isinstance(value, (int, float)) and isinstance(was, (int, float)) and key != "_cams":
                d = value - was
                if abs(d) > MOVED.get(key, MOVED_POS):
                    moved.append(f"{key}{'+' if d > 0 else '-'}")
        out.append((label, " ".join(moved) or "nothing", whole))
    return out


def role(p: Packet) -> Role:
    if p.ch in ("connect", "actions"):
        return Role("send")
    if p.ch == "observations":
        return Role("stream", "observations", form=form(p))
    raise ValueError(f"LeKiwi has no channel {p.ch!r}")


def relay(robot_host: str, listen: str, out: Writer, stop: threading.Event, ready: threading.Event) -> None:
    """Relay between the SDK (at `listen`) and the host (at `robot_host`) until `stop`; `ready` once its ports are
    bound. ZeroMQ connects to the host from the address the system routes it through."""
    context = zmq.Context()
    c_act = context.socket(zmq.PULL)
    c_obs = context.socket(zmq.PUSH)
    c_obs.setsockopt(zmq.SNDHWM, 2)
    r_act = r_obs = None
    try:
        c_act.bind(f"tcp://{listen}:{CMD_PORT}")
        c_obs.bind(f"tcp://{listen}:{OBS_PORT}")
        poller = zmq.Poller()
        poller.register(c_act, zmq.POLLIN)
        poller.register(c_obs, zmq.POLLOUT)  # a bound PUSH can send once a client has connected
        ready.set()

        def connect(now: float) -> None:
            nonlocal r_act, r_obs
            poller.unregister(c_obs)
            out.add(ROBOT, "connect", now)
            r_act = context.socket(zmq.PUSH)
            r_act.connect(f"tcp://{robot_host}:{CMD_PORT}")
            r_obs = context.socket(zmq.PULL)
            r_obs.connect(f"tcp://{robot_host}:{OBS_PORT}")
            poller.register(r_obs, zmq.POLLIN)

        while not stop.is_set():
            for sock, _ in poller.poll(100):
                now = time.perf_counter()
                if sock is c_obs:
                    if r_act is None:  # one look can say both this and an action, and the action connects it first
                        connect(now)
                elif sock is c_act:
                    message = c_act.recv()
                    if r_act is None:
                        connect(now)
                    out.add(ROBOT, "actions", now, **payload(message))
                    r_act.send(message)
                else:
                    frames = r_obs.recv_multipart()
                    out.add(SDK, "observations", now, **payload(frames[0]),
                            pictures=tuple(_picture(f) for f in frames[1:]))
                    try:
                        c_obs.send_multipart(frames, flags=zmq.NOBLOCK)
                    except zmq.Again:  # the SDK cannot take it: dropped, as the host drops it
                        pass
    finally:
        for s in (c_act, c_obs, r_act, r_obs):
            if s is not None:
                s.close(linger=0)
        context.term()


@dataclass(frozen=True)
class Unconnected:
    """A transport whose SDK has not connected yet: no sockets."""


@dataclass(frozen=True)
class Connected:
    """A transport whose SDK has connected: the PUSH its actions go on and the PULL its observations come from."""

    push: zmq.Socket
    pull: zmq.Socket


@dataclass(frozen=True)
class Closed:
    """A transport closed, its sockets with it."""


_NEXT: dict[type, frozenset[type]] = {Unconnected: frozenset({Connected, Closed}), Connected: frozenset({Closed}),
                                      Closed: frozenset()}
_OWNER = "LeKiwi's replay transport"


class Transport:
    """The SDK's side for a replay, as `LeKiwiClient` opens it: on `connect`, a PUSH to 5555 (CONFLATE) and a PULL from
    5556 (a receive queue of 2); each observation is passed to `received` stamped by `clock`. (`client` is the
    system's.)

    Its `state`: unconnected until the recording's `connect` (connected, with the two sockets), and closed by `close`
    from either. A connect when connected, or an action before it, is refused (`send`). `connected` is the listener's
    wake-up, set by the move into connected; the listener takes the PULL from there and stops once closed."""

    def __init__(self, host: str, client: str, clock, received):
        self.host, self.clock, self.received = host, clock, received
        self.context = zmq.Context()
        self.state: Unconnected | Connected | Closed = Unconnected()
        self.connected = threading.Event()
        self.thread = threading.Thread(target=self._listen, daemon=True)
        self.thread.start()

    def _to(self, new: Unconnected | Connected | Closed) -> None:
        if type(new) not in _NEXT[type(self.state)]:
            raise no_move(_OWNER, self.state, new)
        self.state = new
        if isinstance(new, Connected):
            self.connected.set()

    def _listen(self) -> None:
        while not self.connected.wait(0.05):
            if isinstance(self.state, Closed):
                return
        state = self.state
        if not isinstance(state, Connected):  # closed as it connected
            return
        while not isinstance(self.state, Closed):
            if state.pull.poll(50, zmq.POLLIN):
                frames = state.pull.recv_multipart()
                self.received(Packet(self.clock(), SDK, "observations", **payload(frames[0]),
                                     pictures=tuple(_picture(f) for f in frames[1:])))

    def send(self, p: Packet) -> None:
        state = self.state
        match p.ch, state:
            case "connect", Unconnected():
                push, pull = self.context.socket(zmq.PUSH), self.context.socket(zmq.PULL)
                try:
                    push.connect(f"tcp://{self.host}:{CMD_PORT}")
                    push.setsockopt(zmq.CONFLATE, 1)
                    pull.connect(f"tcp://{self.host}:{OBS_PORT}")
                    pull.setsockopt(zmq.RCVHWM, 2)
                except BaseException:  # held by no state yet: closed here, or `close` would wait on them for good
                    push.close(linger=0)
                    pull.close(linger=0)
                    raise
                self._to(Connected(push, pull))
            case "actions", Connected(push=push):
                push.send(p.text.encode() if p.text is not None else p.data)
            case "connect" | "actions", _:
                raise refused(_OWNER, "send", state)
            case _:
                raise ValueError(f"the SDK sends nothing on {p.ch!r}")

    def close(self) -> None:
        old = self.state
        if isinstance(old, Closed):
            raise refused(_OWNER, "close", old)
        self._to(Closed())
        self.thread.join(timeout=5)
        if isinstance(old, Connected):
            old.push.close(linger=0)
            old.pull.close(linger=0)
        self.context.term()
