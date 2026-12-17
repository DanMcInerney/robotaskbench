"""Serve a running episode over ZeroMQ: to a program that drives the robot by RTB's own verbs (the house's runs, the
tests), or, in a world that serves a solver in a box, to that box's task channel alone (rtb/core/channel.py).

The world runs in real time in this process and never waits for the client. A client sees only what a robot would:

    {"op": "hello"}                         -> {"ok": true}: the client has started (starts the clock); a kit adds
                                               `interface` (its commands, in RTB's verbs), and a case that
                                               asks a question `answers` (the answers it takes)
    {"op": "observe"}                       -> the robot's observation, with its camera frame if it has one
    {"op": "observe", "image": false}       -> the same without the frame's pictures (`data`; the metadata stays)
    {"op": "command", "cmd": {...}}         -> {"ok": bool, "reason": str | None}
    {"op": "status"}                        -> {"t", "over", "limit_s", "capabilities"}: time, whether the limit has
                                               passed, and what the body can do; a kit adds robot, product, commands
    {"op": "report", "answer": "kitchen"}   -> {"ok": bool, "reason": str | None}: the answer to the case's question
                                               (an Inspect case), judged by the world as it is now; only the first
                                               answer taken counts, and the reply never says whether it was right
    {"op": "usage", "tokens_in": 9000, ...} -> {"ok": bool, "reason": str | None}: what the client spent (the result's
                                               `cost`, core/usage.py): tokens_in, tokens_out, tokens_cached_in, usd,
                                               turns, tool_calls, each a number or null. Optional; the last one
                                               counts, and one sent after its part is over, while the world still
                                               answers, is written into the saved result. A client that sends none
                                               has its cost unknown (null)
    {"op": "close", "task": 1}              -> {"ok": bool, "reason": str | None}: the client declares it is done; its
                                               commands end now. `task`, optional: the number of the task it closes,
                                               refused if another is given
    {"op": "task"}                          -> {"ok": true, "n", "say", "given_t", "closed"}: the task given now, its
                                               number from 1 and its sentence, when it was given, and whether it is over
                                               (then with `ended_by`: its `close`, its `limit`, or its `owner`'s stop)

Each request is read once, into a value of its own bounded kind (rtb/core/requests.py), and one that can't be is refused
with nothing of it kept: what a client sends goes no further than that.

A case with several tasks (`Case.tasks`) gives them one at a time. `hello` adds `several`. A `close` of a task that is
not the last ends that task alone: its reply adds `more` and `next_t`, the time the next is given, once the claim has
been judged over its window; the link stays up, but commands and answers are refused until `next_t`.
Motion already underway can still break the claim. A `close` with a `task` that isn't the one given is refused,
its reply's `task` saying which is, and changes nothing: one sent again after its answer was lost, or that the task's limit came before,
never ends the next task. One with no `task` closes whichever is given as it comes. `status` adds `task`, what `task`
returns, and its `limit_s` is then the time by which the task given must be closed (and its `task` has `directions`, the
owner's way to it from where the task before ends, for a body with no camera here); a task not closed by then is ended
there, and the next given the same way. The next task follows whatever the referee made of the last, so that it comes
says nothing of how the last went. Nothing says how many are to come: the last `close` answers as a single task's does.
Once the agent's part is over (its close, or the limit), a close, command or report is refused, its reason
saying when it ended and by what, and `ended_t` that time (`Side.refused_as_over`): a late close is not the
agent's. The first close after the limit is kept as the result's `client_closed_late_t`, the result written again if
it comes while the server lingers.

A world that serves a solver in a box (`sealed`: a trial's `python -m rtb.trial --sealed`, rtb/trial/trial.py) answers only
`SEALED_OPS`, and refuses every other op saying so. Those are what the box's task channel carries
(rtb/core/channel.py: `status`, `task`, `report`, `close`, `usage`) and `hello`, the first word, which the trial's
owner gives. A solver drives its robot through the product's own link alone, so it has no `observe` and no `command`,
and `hello` and `status` give none of a kit's interface (its commands) and none of RTB's names for what the robot can
do (`capabilities`). `usage` is answered whether or not the solver's part is over, and one that comes after the result
is saved corrects its cost.

Nothing from the referee reaches the client: not success, the score, safety events or distances to people. The
episode does not end on success either, because knowing when it is done is the agent's job; it ends when the client
closes it or the time limit passes, and the harness alone receives the result (`serve_episode`'s return value and
`out_dir`). The claim is then checked: the world runs on in real time for the case's hold window with no commands
(`observe` and `status` still answer, and `status` says over), and the success check must hold at the close and all
through the window. A client that never closes is judged the same way at the limit.

A camera frame is part of the observation: `camera` is {"t", "format", "width", "height", "data"}, where `data` is the
base64 of a compressed image taken at sim time `t`; before the first frame there is none. A robot with
further cameras (LeKiwi's wrist camera) adds `views`: {name: {"format", "width", "height", "data"}}, of the same moment.
A product whose stream carries no capture time (LeKiwi's JPEGs) serves `camera` without `t` (`Plant.agent_obs`);
the bridge still records the frames the client saw by their `t` in the robot's `eyes/seen.json` (rtb/record).
Frames are only ever served, never written: the trace, the commands and the result hold no image data.

A kit with a wire (`wire`, `rtb/kits/wire.py`) is also driven over its product's own protocol, by the product's own
client library; the wire reads only what `observe` would return, and its commands land between ticks like these. Once
the agent's part is over the wire is cut (`Wire.cut`, before the next tick): its link carries nothing either way.

The clock starts at the client's first request. A trial's owner gives that first word as it launches its solver
(`Trial.start_clock`), so the solver's start-up and its first turn of thinking are both charged, while building the
world is not. A kit on the real-time
host (`on_wall_clock`, rtb/hosts/realtime/kit.py) is the exception: its robot booted on the wall clock and can't hold still
for a request, so its episode starts at the ready line, and between ticks the bridge answers only what has come, since the
world serves the robot's device calls while it would otherwise wait. Its result's `client_connected` says whether any
request reached the bridge in the episode.

A match (`Case.match`) has a client per solver, each on an endpoint of its own (`serve_episode`'s `endpoint`, an
address per side) and bound to its side (`_Endpoint`): whatever comes on an endpoint is answered from its side alone
(its robot's observation, its commands and their log rows, its status, report, usage, close and task), and no op takes
a robot's name, so nothing a client sends reads or changes the other side. A close ends its own side's part, and the
match goes on (rtb/core/episode.py). The clock starts at the first request on either endpoint. The match's record
carries each client's fields above in its side's result. Sealed, each endpoint is at the world's own address on its
side's network, which the seal gives (rtb/trial/trial.py). A match's kit with a wire has one for each side
(`wire`, {"a": ..., "b": ...}), each attached to its side's robot and cut when that side's part is over, the other's
going on; a side still on its wire when the match ends (its decision or its limit, with no window after either) is cut
then, as the world stops; sealed, each is at the world's own address on its side's network too.

The client can't stop the world, whatever it sends (`_serve`). A request is one frame, a JSON object of at most
MAX_REQUEST_BYTES; anything else is refused in one frame, and the world goes on. A world on real time gives requests
WALL_PASS_S at most once a tick's moment has come, so a flood delays its sender's replies, not the world. A client that
sends what can only be an attack on the world is hung up on: a request of more than MAX_REQUEST_FRAMES frames, or the
world's memory growing past MAX_GROWTH_BYTES, which is all that shows of a request that never ends. The socket is
closed and never bound again, the world goes on to its limit with no client, and the result's `client_hung_up` says when
and why (a solver fault, rtb/trial/classify.py). In a match only the endpoint the request came on is hung up, but the
world's memory can't say whose request grew it, so that hangs up both.

Whoever runs the server can stop it (`stop`: `python -m rtb.trial` sets it on a SIGTERM or Ctrl-C that comes once it serves, and
ends at once on one before that: rtb/trial/world.py), in any of its phases (`_Built` and the rest), and never as a solver's
close. One set while its robots boot is taken once they have. Waiting for a first request, it saves its result at once; driving, the episode is stopped between ticks (`Episode.stop`: the task given
is judged over its window, no more are given, and a match ends there); saving, it saves all the same; and lingering, it
goes. The result of an episode that its owner ended says so (`stopped_by`, or a match's `ended_by`), and no such run is
counted (rtb/trial/classify.py).
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zmq

from ..hosts import machine
from ..moves import no_move
from ..record import eyes
from . import lifeline, untrusted
from . import requests as asked
from .bridge_client import DEFAULT_ENDPOINT
from .case import Case
from .episode import Driver, Episode, drive
from .plant import Plant
from .channel import OPS as TASK_OPS
from .recorder import write_result
from .side import Judging, Side

CLIENT_OPS = asked.OPS
events_by = "world"  # who a served world's lines in its trial's events are by
# a sealed world's: what a solver's task channel carries (rtb/core/channel.py's `OPS`), and `hello`, which its owner
# sends to start a clock that waits for a first request
SEALED_OPS = ("hello", *TASK_OPS)
# A pass's time for requests once its deadline has come, after which the tick goes first: the world's step thread answers
# them, so a client that floods them can't hold the step, the robot's device calls or a board's schedule, or make the
# world lag past its limit, and invalidate its own run (`_serve`). Every served world is paced to real time.
WALL_PASS_S = 0.001
# Far past any real request, a short JSON object: a longer one is refused by its size. ZeroMQ itself hangs up on a client
# that sends a frame longer than MAX_FRAME_BYTES, so none can fill the world's memory with frames it will then refuse.
MAX_REQUEST_BYTES = 64 * 1024
MAX_FRAME_BYTES = 16 * MAX_REQUEST_BYTES
# A request is one frame: past this many, the client is hung up on (`_read`).
MAX_REQUEST_FRAMES = 8
# ZeroMQ shows a message only once it is whole, and holds its frames until then without limit: RCVHWM counts whole messages
# and MAXMSGSIZE one frame, so a request that never ends (from a client written by hand: libzmq's own sends none until its
# last frame) reaches `_serve` not at all. All that shows of it is this process's memory, 160 MB for 45 MB sent, so a world
# grown this much since it first listened hangs up on its client. A margin, not a measure of what a world grows by itself:
# memory can't say whose it is, so it is set well past what a run should need, and short of troubling the machine.
MAX_GROWTH_BYTES = 2 * 1024**3


class _HangUp(Exception):
    """A client is to be hung up on for the rest of the run, the one on `sock`; the message says why. With no socket
    (the world's memory, which can't say whose request grew it) every client is."""

    def __init__(self, why: str, sock=None):
        super().__init__(why)
        self.sock = sock


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _without_pictures(frame: dict) -> dict:
    """A camera frame with the pictures left out (`data`), the further cameras' (`views`) too."""
    out = {k: v for k, v in frame.items() if k != "data"}
    if "views" in out:
        out["views"] = {name: {k: v for k, v in view.items() if k != "data"} for name, view in out["views"].items()}
    return out


def free_endpoint() -> str:
    """A local endpoint on a free port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{s.getsockname()[1]}"


def serve_episode(
    plant: Plant,
    case: Case,
    seed: int,
    *,
    endpoint: str | dict[str, str] = DEFAULT_ENDPOINT,
    control_dt: float = 0.05,
    linger_s: float = 5.0,
    out_dir: Path | None = None,
    agent: str = "bridge",
    first_request_timeout_s: float = 300.0,
    on_ready=None,
    wire=None,
    stop: threading.Event | None = None,
    sealed: bool = False,
    house: dict[str, str] | None = None,
) -> dict:
    """Run one real-time episode while answering its clients, one per solver. Returns the result, for the harness only.

    `endpoint` is where a solver's client reaches the bridge: a lone solver's one address, or a match's address for
    each side, {"a": ..., "b": ...}, each bound to its side alone (`_Endpoint`). A match's result is its record
    (`Episode.result`), each side's result with its own client's fields. `wire` is a lone solver's kit's wire, or a
    match's one for each side, {"a": ..., "b": ...}.

    The result is saved as soon as the episode ends: after the hold window that follows a close or the limit. The
    server then keeps answering for `linger_s`, until every client has closed or `stop` is set: `status` says the
    episode is over, `observe` still works, and commands are refused, so an agent learns it is over instead of
    retrying. `stop` is its owner's, in any phase (the module's text), and while it lingers it is how the seal lets a
    world go once its agent has exited.

    The server's phases are below (`_Built` and the rest). Only once it is `_Saved`, holding the result, do a late close
    and a hang-up amend the saved result and write it again (`amend`).

    `house` gives the sides the house plays, each with its level (rtb/core/runner.py's `HOUSE_LEVELS`): a lone
    solver's `{"robot": "reference"}`, or a match's side. Such a side has no client, no endpoint and no wire: its
    robot is driven in this process by the house's agent, through its kit's pilot, as an in-process run's is
    (`runner.run_match`), and on the real-time host through RTB's relay on that robot alone (`kits.wire.relayed`).
    The house reads the true positions and speaks from the robot's own computer with no radio link between: a
    sparring partner, not a peer. A world every side of which the house plays waits for no first request.
    """
    from ..kits.wire import relayed

    stop = threading.Event() if stop is None else stop  # never set, with no owner to stop it
    house = dict(house or {})
    entities = [view.side or view.robot.entity for view in case.sides()] if case.is_multi_robot else ["robot"]
    if unknown := sorted(set(house) - set(entities)):
        raise ValueError(f"{case.id}: the house was given {unknown}, and its sides are {entities}")
    addresses = _addresses(case, endpoint, tuple(house))
    wires = _wires(case, wire, tuple(house))  # each solver's wire, by its side's entity
    # RTB's relay on a real-time robot unsealed, and on a robot the house plays; never on a sealed solver's
    case = relayed(case, sealed=sealed, house=tuple(house))
    # Firmware needs its endpoints before reset starts the robot's program. Wires that
    # read sensor settings or joint limits need the adapters built by this reset.
    after_reset = []
    for entity, w in wires.items():
        if getattr(w, "attach_after_reset", False):
            after_reset.append((entity, w))
        else:
            w.attach(plant, entity)
    # Made before the plant's reset, though bound only below: the world's first ZeroMQ socket starts the library's own threads
    # and took 25-45 ms there, holding the interpreter's lock. After the reset that holds the physics' first step after the
    # boot late (9 November: the Microduck's daemons then waited past the 27 ms they allow; the devices process answers now).
    # A ROUTER, not a REP, which reads a request's envelope inside libzmq, in one call nothing can bound (3 million frames
    # held it 0.9 s) and that blocks for good on a request with none. A ROUTER hands every frame over to `_read`.
    socks = {}
    for entity in addresses:
        socks[entity] = sock = zmq.Context.instance().socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.MAXMSGSIZE, MAX_FRAME_BYTES)
    played = _house(case, house)  # each house side's agent, by its side's entity
    try:
        ep = Episode(plant, case, seed, clock="realtime", control_dt=control_dt, out_dir=out_dir, label="agent",
                     looks_for=_looks(case, played))
    except BaseException:
        for sock in socks.values():
            sock.close()
        raise
    ends = [_Endpoint(ep.sides[entity], sock) for entity, sock in socks.items()]  # in the sides' order
    phase: _Phase = _BUILT

    def to(new: _Phase) -> None:
        nonlocal phase
        if type(new) not in _NEXT[type(phase)]:
            raise no_move(f"the bridge serving {case.id}", phase, new)
        phase = new

    try:  # the sockets are the endpoints' from here: the `finally` closes the ones still open
        for entity, w in after_reset:
            w.attach(plant, entity)
        for entity, w in wires.items():
            ep.sides[entity].commands_logged = w.logs_commands
        if wires:
            # a tick is stepped once its control_dt has passed on the wall clock (`_Client.serve`), so simulated time s is
            # served at the clock's start + s + control_dt: a program serving the solver's own client waits for that, and
            # the clock's lag is measured from it
            plant.pace(lambda s: ep.pacer.sync(s, lead_s=control_dt))
        for entity, sock in socks.items():
            address = addresses[entity]
            sock.bind(address)
            if address.startswith("ipc://"):  # a sealed agent's, which runs as its own user (rtb/trial/trial.py)
                os.chmod(address[len("ipc://"):], 0o666)
        robots = list(getattr(plant, "adapters", {}).values())  # a lone solver's robot, or a match's two
        wall_clock = any(getattr(robot, "on_wall_clock", False) for robot in robots)
        resident_at_start = _resident_bytes()
        for look in [getattr(robot, "before_ready", None) for robot in robots] if sealed else []:
            if look is not None:  # a run that's void already fails its boot here: no solver is started on it (kit.py)
                look()
        if on_ready is not None:
            on_ready()  # the world is built and every socket is listening
        ops = SEALED_OPS if sealed else CLIENT_OPS
        if ep.radio is None:
            ops = tuple(op for op in ops if op != "radio")
        drivers = _house_drivers(case, played, plant, ep)

        def part(result: dict, e: _Endpoint) -> dict:
            """Where `result` keeps what `e`'s client did: a lone solver's result itself, or its side's in a match's."""
            return result["sides"][e.side.entity] if case.is_multi_robot else result

        def amend(fields: dict[_Endpoint, dict]) -> None:
            """While the server lingers, the saved result is final but for what `fields` gives each endpoint's client (a
            late close, a hang-up): written into it, and the result written again. Nothing while the episode runs."""
            if not isinstance(phase, _Saved) or not fields:
                return
            for e, more in fields.items():
                part(phase.result, e).update(more)
            if out_dir is not None:
                write_result(phase.result, out_dir)

        def interface(e: _Endpoint) -> dict | None:
            """A kit's own interface (its commands, in RTB's verbs); none to a solver in a box, which has the
            product's own."""
            return None if sealed else plant.interface(e.side.entity)

        def task(e: _Endpoint) -> dict:
            """The task given, as the agent is told it: with the owner's directions for it where the body has no camera
            here, as the prompt gives the first task's (rtb/box/task.py)."""
            from .categories import has_camera

            side = e.side
            leg = side.legs[side.leg]
            blind = bool(leg.brief.directions) and not has_camera(side.case, sealed)
            return {**side.task(), **({"directions": leg.brief.directions} if blind else {})}

        def handle(e: _Endpoint, msg: dict) -> dict:
            """A request on `e`'s endpoint, answered from its side alone: no op names a robot, so none reaches another.
            It is read here (`requests.parse`), and nothing past here sees `msg`."""
            side = e.side
            e.heard = True
            try:
                request = asked.parse(msg, ops)
            except asked.Refused as refused:
                return {"ok": False, "reason": str(refused)}
            match request:
                case asked.Hello():  # the client's harness has started; the clock already runs, from this request
                    iface = interface(e)  # a kit's own commands, in RTB's verbs
                    answers = list(side.case.answer)  # the answers the sentence offers, for the report tool's text
                    return {"ok": True, **({"interface": iface} if iface else {}),
                            **({"answers": answers} if answers else {}), **({"several": True} if side.case.tasks else {})}
                case asked.AskTask():
                    return {"ok": True, **task(e)}
                case asked.Observe(image):
                    obs = _jsonable(plant.agent_obs(side.obs))  # an unstamped camera's frame has lost its `t` here
                    if not image and isinstance(obs.get("camera"), dict):
                        obs["camera"] = _without_pictures(obs["camera"])
                    elif isinstance(obs.get("camera"), dict) and obs["camera"].get("data"):
                        taken = float(side.obs["camera"]["t"])  # the harness keeps its time, whatever the client sees
                        if not e.seen or e.seen[-1] != taken:
                            e.seen.append(taken)
                    return obs
                case asked.Radio(text):
                    if side.ended or side.over:
                        return {"ok": False, "reason": "radio unavailable"}
                    if text is None:
                        messages, e.inbox = e.inbox, []
                        return {"ok": True, "messages": messages}
                    # The sender is the socket's owner. Delivery, distance and LOS are private.
                    ack = side.command({"verb": "radio_send", "payload": text})
                    return {"ok": True} if ack["ok"] else ack
                case asked.Status():
                    out = {"t": ep.t, "over": side.ended or side.over, "limit_s": side.limit_s}
                    if side.case.tasks:  # the task given, and the time by which it must be closed
                        out.update(limit_s=round(side.leg_t0 + side.leg_limit_s, 3), task=task(e))
                    if not sealed:  # RTB's own vocabulary for what the robot can do: a sealed agent has the product's
                        out["capabilities"] = sorted(plant.capabilities)
                    iface = interface(e)
                    if iface:  # a kit: which product, and its commands
                        out.update({k: iface[k] for k in ("robot", "product", "commands")})
                    return out
                case asked.Spent(usage):  # taken while the world answers, its part over or not: a solver knows
                    side.usage = usage    # what it spent only once it has done its work
                    amend({e: {"cost": usage.block()}})
                    return {"ok": True}
                case asked.Signal(kind, retry_after_s, provider, detail, fatal):
                    # Anti-cheat: never grant run-wide fatal circuit-breaker authority to untrusted solver boxes
                    entry = {
                        "kind": kind,
                        "retry_after_s": retry_after_s,
                        "provider": provider,
                        "detail": detail,
                        "fatal": False,
                        "requested_fatal": bool(fatal),
                        "source": "task_channel",
                        "t_s": round(ep.t, 3),
                    }
                    if len(side.signals) < 32:
                        side.signals.append(entry)
                        amend({e: {"upstream_signals": list(side.signals)}})
                    return {"ok": True, "signal": entry}
            late = side.late_close_t  # the rest are the side's: each is refused once the agent's part is over
            reply = side.send(request)
            if late is None and side.late_close_t is not None:
                amend({e: _late_close(side)})
            return _jsonable(reply)

        def hang_up(hung: _HangUp) -> list[_Endpoint]:
            """The client `hung` names is gone for the rest of the run (`_Endpoint.hang_up`); one it names none of (the
            world's memory, which can't say whose request grew it) is every client still there. Returns those hung up on."""
            gone = [e for e in ends if isinstance(e.line, _Open) and (hung.sock is None or e.line.sock is hung.sock)]
            for e in gone:
                e.hang_up(round(ep.t, 3), str(hung))
            amend({e: {"client_hung_up": e.hung_up} for e in gone})
            return gone

        def watch_memory() -> None:
            if _resident_bytes() - resident_at_start > MAX_GROWTH_BYTES:
                raise _HangUp(f"the world's memory grew by more than {MAX_GROWTH_BYTES / 1024**3:g} GiB, "
                              "as a request that never ends makes it")

        def serve_until(wall_deadline: float) -> None:
            while True:
                live = [(e, e.line.sock) for e in ends if isinstance(e.line, _Open)]
                try:
                    if live:
                        watch_memory()
                    _serve([(sock, lambda msg, e=e: handle(e, msg)) for e, sock in live], ep.pacer, wall_deadline)
                    return
                except _HangUp as hung:
                    hang_up(hung)  # and the rest of the pass, with the clients still there, or none

        def first_request() -> bool:
            try:
                came = _first_request(socks, wires, first_request_timeout_s, watch_memory, stop)
            except _HangUp as hung:
                for e in hang_up(hung):
                    e.knocked = True  # someone was there: the world goes on to its limit with no client
                return True
            for e in ends:
                e.knocked = came is not None and e.side.entity in came
            return came is not None

        if not wall_clock and ends:
            to(_AWAITING)
        if wall_clock or not ends or first_request():
            to(_DRIVING)  # from a client's first word, or on the wall clock from the ready line
            ep.pacer.start()
            wait_s = 0.0 if wall_clock else control_dt
            for e in ends:
                drivers[e.side.entity] = _Client(e, serve_until, wait_s, wires.get(e.side.entity))
            if not ends:  # the house alone: nothing answers between its ticks, which are still paced to the wall clock
                drivers[entities[0]] = _Paced(drivers[entities[0]], wait_s)

            def given(side: Side) -> None:  # a later task, into the trial's events (rtb/core/lifeline.py)
                whose = {} if not case.is_multi_robot else {"side": side.entity}
                lifeline.append(out_dir, events_by, "running", k=side.leg + 1, t=round(ep.t, 3), **whose)

            told = out_dir is not None and sealed  # a trial's world: its life is on record (rtb/trial/life.py)
            drive(ep, *(drivers[entity] for entity in entities), stop=stop.is_set,
                  on_task=given if told else None,
                  on_settling=(lambda: lifeline.append(out_dir, events_by, "settling", t=round(ep.t, 3))) if told
                  else None)
            for w in wires.values():  # a match ends with no window after it: a side still on its wire is cut at the end
                if not w.is_cut:
                    w.cut()
        else:
            ep.pacer.start()
            if stop.is_set():
                ep.stop()
        result = ep.result(*(played[entity].name if entity in played else agent for entity in entities))
        evidence = {}
        for e in ends:
            p = part(result, e)
            p.update({"client_closed_t": e.side.closed_t, "client_connected": e.knocked or e.heard,
                      **_late_close(e.side), **({"client_hung_up": e.hung_up} if e.hung_up else {})})
            if e.seen:
                p["camera_frames_seen"] = len(e.seen)
                if out_dir is not None:
                    seen_at = eyes(out_dir, e.side.entity) / "seen.json"  # beside its pictures
                    evidence[str(seen_at)] = lambda seen_at=seen_at, seen=e.seen: _write_seen(seen_at, seen)
        ep.save(result, out_dir, evidence)
        lingers = isinstance(phase, _Driving)  # a client may be there still
        to(_Saved(result))  # final now, but for what `amend` adds while lingering
        end = ep.pacer.wall_s() + (linger_s if lingers else 0.0)
        while any(e.lingering for e in ends) and ep.pacer.wall_s() < end and not stop.is_set():
            serve_until(min(end, ep.pacer.wall_s() + 0.1))  # a close, in time or not, ends a client's linger
    finally:
        to(_CLOSED)
        for e in ends:
            if isinstance(e.line, _Open):
                e.line.sock.close()
        ep.close()
    return result


def _house(case: Case, house: dict[str, str]) -> dict:
    """The house's agent for each side it plays, by the side's entity: its level's (`runner.HOUSE_LEVELS`)."""
    from .agents import AGENTS
    from .runner import HOUSE_LEVELS

    if unknown := sorted(set(house.values()) - set(HOUSE_LEVELS)):
        raise ValueError(f"{case.id}: the house has no level {unknown}; its levels are {sorted(HOUSE_LEVELS)}")
    return {entity: AGENTS[HOUSE_LEVELS[level]]() for entity, level in house.items()}


def _looks(case: Case, played: dict) -> dict[str, float]:
    """What the house's agents look for from the truth (`Agent.looks_for`), for the engine to trace."""
    views = {(view.side or view.robot.entity): view for view in case.sides()} if case.is_multi_robot else {"robot": case}
    looks: dict[str, float] = {}
    for entity, agent in played.items():
        for seen, max_m in agent.looks_for(views[entity]).items():
            looks[seen] = max(looks.get(seen, 0.0), max_m)
    return looks


def _house_drivers(case: Case, played: dict, plant: Plant, ep: Episode) -> dict:
    """A driver for each side the house plays, by its side's entity: its agent in its kit's pilot, reset on its side's
    view of the case, as an in-process run's is (rtb/core/runner.py). It spends nothing. A lone one's run stops at the
    first time its task's check holds, as `runner.run_episode`'s does; a match's sides never stop at their own success,
    and the match ends at its decision."""
    from ..kits.pilot import piloted
    from .runner import _InProcess
    from .usage import Usage

    views = {(view.side or view.robot.entity): view for view in case.sides()} if case.is_multi_robot else {"robot": case}
    drivers = {}
    for entity, agent in played.items():
        side = ep.sides[entity]
        agent = piloted(views[entity], agent, plant)
        agent.reset(views[entity], ep.world, side.obs)
        side.usage = Usage.scripted()
        drivers[entity] = _InProcess(agent, not case.is_multi_robot, entity)
    return drivers


class _Paced(Driver):
    """A house's driver in a world no client is served in: before each of its ticks it waits for the tick's moment on
    the wall clock, as a client's pass would have (`_Client.serve`). All else is the driver's own."""

    def __init__(self, inner: Driver, wait_s: float):
        self.inner, self.wait_s, self.entity, self.closes = inner, wait_s, inner.entity, inner.closes

    def serve(self, ep: Episode) -> None:
        left = ep.t + self.wait_s - ep.pacer.wall_s()
        if left > 0:
            waited = time.perf_counter()
            time.sleep(left)
            ep.pacer.idle(time.perf_counter() - waited)

    def act(self, ep: Episode):
        return self.inner.act(ep)

    def done(self, ep: Episode) -> bool:
        return self.inner.done(ep)

    def task(self, ep: Episode) -> None:
        self.inner.task(ep)

    def after_tick(self, ep: Episode) -> None:
        self.inner.after_tick(ep)

    def stop(self, ep: Episode) -> bool:
        return self.inner.stop(ep)


def _addresses(case: Case, endpoint: str | dict[str, str], house: tuple[str, ...] = ()) -> dict[str, str]:
    """Where each solver's client reaches the bridge, by its side's entity: a lone solver's one address, or a
    match/roster's one per side, each its own (sealed, each the world's own: rtb/trial/trial.py). A side the house
    plays (`house`) has none."""
    if not case.is_multi_robot:
        if "robot" in house:
            return {}
        if not isinstance(endpoint, str):
            raise ValueError(f"{case.id} has one solver: its bridge takes one address, got {endpoint!r}")
        return {"robot": endpoint}
    sides = [(view.side or view.robot.entity) for view in case.sides() if (view.side or view.robot.entity) not in house]
    if not sides:
        return {}
    if (not isinstance(endpoint, dict) or sorted(endpoint) != sorted(sides)
            or len(set(endpoint.values())) != len(sides)):
        raise ValueError(f"{case.id} has multiple solvers: its bridge takes an address of its own for each side, "
                         f"{{{', '.join(f'{s!r}: ...' for s in sides)}}}, got {endpoint!r}")
    return {side: endpoint[side] for side in sides}


def _wires(case: Case, wire, house: tuple[str, ...] = ()) -> dict:
    """Each solver's wire by its side's entity: a lone solver's one (or none), or a match/roster's one for each side
    (or none), each its own. A side the house plays (`house`) has none."""
    if not case.is_multi_robot:
        if isinstance(wire, dict):
            raise ValueError(f"{case.id} has one solver: its bridge takes one wire, got one for each of {sorted(wire)}")
        return {} if wire is None or "robot" in house else {"robot": wire}
    if wire is None:
        return {}
    sides = [(view.side or view.robot.entity) for view in case.sides() if (view.side or view.robot.entity) not in house]
    if not sides:
        return {}
    if not isinstance(wire, dict) or sorted(wire) != sorted(sides) or len({id(w) for w in wire.values()}) != len(sides):
        raise ValueError(f"{case.id} has multiple solvers: its bridge takes a wire of its own for each side, "
                         f"{{{', '.join(f'{s!r}: ...' for s in sides)}}}, or none, got {wire!r}")
    return {side: wire[side] for side in sides}


def _write_seen(path: Path, seen: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(seen), encoding="utf-8")


# The server's phases (`serve_episode`), and what its owner's stop does in each (the module's text).
@dataclass(frozen=True)
class _Built:
    """The world is built and the robots booted; its sockets start listening, and the ready line is given. A stop asked
    for by now is taken in the next phase."""


@dataclass(frozen=True)
class _Awaiting:
    """Listening, its clock not started: a client's first request starts it. Not on the wall clock, which is driven from
    the ready line."""


@dataclass(frozen=True)
class _Driving:
    """The episode runs, its clients answered between its ticks, through its hold window, and then its result is
    saved."""


@dataclass(frozen=True)
class _Saved:
    """The result is saved, as it stands but for what `amend` adds, and the server lingers if it drove."""

    result: dict


@dataclass(frozen=True)
class _Closed:
    """The sockets are closed and the episode let go of, however it got here."""


_Phase = _Built | _Awaiting | _Driving | _Saved | _Closed
_NEXT: dict[type, frozenset[type]] = {_Built: frozenset({_Awaiting, _Driving, _Closed}),
                                      _Awaiting: frozenset({_Driving, _Saved, _Closed}),
                                      _Driving: frozenset({_Saved, _Closed}), _Saved: frozenset({_Closed}),
                                      _Closed: frozenset()}
_BUILT, _AWAITING, _DRIVING, _CLOSED = _Built(), _Awaiting(), _Driving(), _Closed()


@dataclass(frozen=True)
class _Open:
    sock: zmq.Socket


@dataclass(frozen=True)
class _HungUp:
    t: float
    why: str


class _Endpoint:
    """One solver's client's way in: its socket, bound to its side alone. Whatever comes on it is answered from that
    side (`serve_episode`'s `handle`) and no op takes a robot's name, so a client reaches no other side. Its line is
    `_Open` on its socket until its client is hung up on (`hang_up`), and then `_HungUp` for good, saying when and why:
    the socket is closed and never bound again."""

    def __init__(self, side: Side, sock):
        self.side = side
        self.inbox: list[dict] = []
        self.line: _Open | _HungUp = _Open(sock)  # only `hang_up` changes it
        self.heard = False  # a request reached it: on the wall clock, which waits for none, the only word of a client
        self.knocked = False  # something came for it before the clock started (`_first_request`)
        self.seen: list[float] = []  # the camera frames its client was sent (their simulation times)

    def hang_up(self, t: float, why: str) -> None:
        """Its client is gone for the rest of the run, at `t`, for `why`. Closing costs this thread microseconds:
        ZeroMQ's reaper thread frees what it holds."""
        new = _HungUp(t, why)
        if not isinstance(self.line, _Open):
            raise no_move(f"side {self.side.entity}'s endpoint", self.line, new)
        self.line.sock.close(linger=0)
        self.line = new

    @property
    def hung_up(self) -> dict | None:
        """When its client was hung up on, and why, as the result keeps it (`client_hung_up`); None if it was not."""
        return {"t": self.line.t, "why": self.line.why} if isinstance(self.line, _HungUp) else None

    @property
    def lingering(self) -> bool:
        """Its client may still close: it has not, in time or late, and was not hung up on."""
        return isinstance(self.line, _Open) and self.side.closed_t is None and self.side.late_close_t is None


SERVING_ENDS_S = 60.0  # for a stopped episode in a thread to end (`serving`): its hold window, and its files


@contextmanager
def serving(plant: Plant, case: Case, seed: int, *, wire=None, linger_s: float = 0.0,
            first_request_timeout_s: float = 60.0, result: dict | None = None):
    """`serve_episode` in a thread, for a client in this process: yields the bridge's endpoint once the server listens,
    so the episode's clock starts at the client's first packet, as a served one's does. On exit the episode is stopped,
    as its owner stops one (the module's text), and the thread joined; `result`, a dict, gets the result. A server that
    failed raises its own error here, whatever its client made of it, and so does one that hasn't ended in
    SERVING_ENDS_S. Only once it has ended is the wire closed, which it reads."""
    endpoint, ready, stop, out = free_endpoint(), threading.Event(), threading.Event(), {} if result is None else result
    failed: list[BaseException] = []

    def run() -> None:
        try:
            out.update(serve_episode(plant, case, seed, endpoint=endpoint, linger_s=linger_s, wire=wire, stop=stop,
                                     first_request_timeout_s=first_request_timeout_s, on_ready=ready.set))
        except BaseException as e:  # noqa: BLE001 (raised in the caller's thread)
            failed.append(e)

    server = threading.Thread(target=run, daemon=True)
    server.start()
    try:
        while not ready.wait(0.1):
            if not server.is_alive():
                raise RuntimeError("the episode ended before it listened")
        yield endpoint
    finally:
        stop.set()
        server.join(timeout=SERVING_ENDS_S)
        if server.is_alive():
            raise RuntimeError(f"the episode served for {case.id} is still running {SERVING_ENDS_S:g} s after it was "
                               "stopped")
        for w in ([] if wire is None else wire.values() if isinstance(wire, dict) else [wire]):
            w.close()
        if failed:
            raise failed[0]


class _Client(Driver):
    """An outside client, on the side `entity`: its requests are answered between ticks, through the hold window too,
    and the limit judges a client that never closed. A match's clients are served together (`serve_until`, every
    endpoint at once): the first's pass waits for the tick's moment, the second's answers what has come since."""

    closes = True

    def __init__(self, endpoint: _Endpoint, serve_until, wait_s: float, wire):
        self.endpoint, self.entity = endpoint, endpoint.side.entity
        self.serve_until, self.wait_s, self.wire = serve_until, wait_s, wire

    def serve(self, ep: Episode) -> None:
        self.serve_until(ep.t + self.wait_s)  # a tick's control_dt, or none on the wall clock: what has come, then the tick
        if self.wire is not None:
            if self.side(ep).ended and not self.wire.is_cut:  # the agent's part is over: from the next tick its link is gone
                self.wire.cut()
            self.wire.receive(ep, ep.plant)  # the product's own packets, read between ticks as the requests are

    def after_tick(self, ep: Episode) -> None:
        if ep.radio is not None:
            inbox = self.endpoint.inbox
            for packet in self.side(ep).obs.get("radio", ()):
                inbox.append({"from": packet["from"], "text": packet["payload"]})
            del inbox[:-32]
        if self.wire is not None:
            self.wire.send(ep, ep.plant)
        phase = self.side(ep).phase
        if isinstance(phase, Judging) and phase.complete(ep.t):
            # Drain the last hold tick before turn() can assign its packets to the next task.
            self.serve_until(ep.pacer.wall_s())
            if self.wire is not None:
                self.wire.receive(ep, ep.plant)


def _serve(served: list[tuple], pacer, wall_deadline: float) -> int:
    """Answer the clients' requests until `wall_deadline` on `pacer`'s clock, then those that have come, and return how
    many it answered. `served` is each client's socket with what answers it (`handle`): one request is read from each
    socket that has one, in turn, so a client's flood holds no other's replies back. Once the deadline has passed and
    the pass has taken WALL_PASS_S it stops, after the requests in hand at the most, however many more wait: they're
    answered in the next passes, between the ticks, so the world keeps its time and only the clients' own replies wait.
    Whatever arrives, one frame goes back, but for a request `_read` hangs up on (`_HangUp`, which `serve_episode`
    takes). With no client left it waits out the pass."""
    began, answered = time.perf_counter(), 0
    socks, handles = [sock for sock, _ in served], [handle for _, handle in served]
    while True:
        wait_ms = max(0, int((wall_deadline - pacer.wall_s()) * 1000))
        waited = time.perf_counter()
        ready = _ready(socks, wait_ms)
        pacer.idle(time.perf_counter() - waited)  # waiting for the client is no stage's cost
        if not ready:
            return answered
        for i in ready:
            sock = socks[i]
            try:
                peer, frames = _read(sock)
            except zmq.ZMQError:  # nothing came after all: the next pass looks again
                return answered
            try:
                reply = ({"ok": False, "reason": "a request is one frame"} if len(frames) != 1
                         else _answer(frames[0], handles[i]))
            except Exception as e:  # a bad request or a plant error must not kill the server: the world keeps going
                reply = {"ok": False, "reason": f"request failed: {e!r}"}
            _send(sock, peer, reply)
            answered += 1
        if pacer.wall_s() >= wall_deadline and time.perf_counter() - began >= WALL_PASS_S:
            return answered


def _ready(socks: list, timeout_ms: int) -> list[int]:
    """Which of the sockets have a request waiting (their places in `socks`), once one has or `timeout_ms` has passed:
    a lone socket's own poll, ZeroMQ's poller for several, and for none (every client hung up on) a wait in which
    nothing comes."""
    if not socks:
        time.sleep(timeout_ms / 1000)
        return []
    if len(socks) == 1:
        return [0] if socks[0].poll(timeout_ms) else []
    poller = zmq.Poller()
    for sock in socks:
        poller.register(sock, zmq.POLLIN)
    came = dict(poller.poll(timeout_ms))
    return [i for i, sock in enumerate(socks) if sock in came]


def _read(sock) -> tuple[bytes, list[bytes]]:
    """One request off the ROUTER socket, without waiting: who sent it (ZeroMQ's first frame), and its frames, less the
    empty one a REQ socket puts before them. Past MAX_REQUEST_FRAMES it reads no further and hangs up."""
    peer, frames = sock.recv(zmq.NOBLOCK), []
    while sock.getsockopt(zmq.RCVMORE):
        frames.append(sock.recv(zmq.NOBLOCK))
        if len(frames) > MAX_REQUEST_FRAMES + (frames[0] == b""):
            raise _HangUp(f"a request of more than {MAX_REQUEST_FRAMES} frames", sock)
    return peer, frames[1:] if frames[:1] == [b""] else frames


def _answer(frame: bytes, handle) -> dict:
    """The reply to a request of one frame, or a refusal of what is no request."""
    if len(frame) > MAX_REQUEST_BYTES:
        return {"ok": False, "reason": f"a request is at most {MAX_REQUEST_BYTES} bytes; this one is {len(frame)}"}
    msg = untrusted.loads(frame)
    if not isinstance(msg, dict):
        return {"ok": False, "reason": "a request is a JSON object"}
    return handle(msg)


def _send(sock, peer: bytes, reply: dict) -> None:
    """Send the reply, or a refusal if it can't be written. A socket that fails to send must not stop the world either."""
    try:
        text = json.dumps(reply)
    except Exception as e:
        text = json.dumps({"ok": False, "reason": f"the reply could not be written: {e!r}"})
    try:
        sock.send_multipart([peer, b"", text.encode()], zmq.NOBLOCK)
    except zmq.ZMQError:
        pass


def _resident_bytes() -> int:
    """This process's resident memory, as the operating system counts it (each host's own way: rtb/hosts/machine)."""
    return machine.host().resident_bytes()


def _late_close(side: Side) -> dict:
    """The result's `client_closed_late_t`, only when the client closed after the limit had ended its part: when it
    did. Not its close (`client_closed_t` stays null), and a run with none keeps the result it had."""
    return {} if side.late_close_t is None else {"client_closed_late_t": side.late_close_t}


def _first_request(socks: dict, wires: dict, timeout_s: float, watch, stop: threading.Event) -> set[str] | None:
    """Wait for any client's first request and attribute it to the requesting robot alone."""
    deadline = time.monotonic() + timeout_s
    entities = list(socks)
    sockets = list(socks.values())
    while time.monotonic() < deadline and not stop.is_set():
        watch()
        came = {entities[i] for i in _ready(sockets, 50)}
        came.update(entity for entity, wire in wires.items() if wire.waiting())
        if came:
            return came
    return None
