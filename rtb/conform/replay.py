"""`rtb dev conform`'s replay: a recording's packets sent to RTB's wire as the SDK sent them, from the recording's start
state.

**The replay keeps what the SDK waited for, and its timers.** Each packet the SDK sent follows the last thing on its
own thread (the robot module's `Role.thread`): the reply to the packet before it there, if the SDK waited for that
reply (`Role.awaited`) and saw it first, or else that packet itself. The first packet of a thread follows the packet
sent before it on any. It goes as long after RTB's reply or packet as it went after the robot's. So an SDK that waits
for each answer (cflib's tables of contents) is replayed as it would run against RTB, and an answer that comes later
from RTB delays what follows instead of reaching a robot still busy, while what an SDK sends from a timer (cflib's
pings, its setpoints) keeps its pace. A reply RTB never sends is waited for its recorded latency plus `WAIT_S`,
whether or not anything follows it. The threads need not end in the recording's order (the slower RTB answers, the
longer the thread that waits for it runs on past the timers'), so the replay listens past whichever packet went last.
"""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass

from .protocol import Pairer, Role, pair, protocol
from .recording import ROBOT, Packet, Recording, Start

WAIT_S = 1.0  # beyond its recorded latency, how long the replay waits for a reply RTB does not send
TAIL_S = 0.5  # how long the replay listens past the recording's last packet


@dataclass(frozen=True)
class Replayed:
    """What a replay sent and got: every packet in time order, and where in it each packet the recording's SDK sent
    went (`sent`, in the recording's order: threads may reorder them)."""

    packets: list[Packet]
    sent: list[int]


@dataclass(frozen=True)
class Anchor:
    """What a sent packet follows: the packet `after` (its index among the sent packets; None for the start), or that
    packet's reply (`reply`), and how long after (`gap`)."""

    after: int | None
    reply: bool
    gap: float


def anchors(rec: Recording, roles: list[Role], answers: dict[int, int]) -> list[Anchor]:
    """Each sent packet's `Anchor`, in order."""
    sent = [i for i, p in enumerate(rec.packets) if p.to == ROBOT]
    out: list[Anchor] = []
    last_on: dict[str, int] = {}  # thread: the index among the sent packets of its last
    for k, i in enumerate(sent):
        t, before = rec.packets[i].t, last_on.get(roles[i].thread)
        if before is None:
            out.append(Anchor(k - 1, False, t - rec.packets[sent[k - 1]].t) if k else Anchor(None, False, t))
        else:
            j = sent[before]
            reply = answers.get(j) if roles[j].awaited else None
            came = rec.packets[reply].t if reply is not None else math.inf
            if came <= t:
                out.append(Anchor(before, True, t - came))
            else:
                out.append(Anchor(before, False, t - rec.packets[j].t))
        last_on[roles[i].thread] = k
    return out


class _Live:
    """The replay's packets as they are sent and arrive, matched as they come, on a clock from the replay's start."""

    def __init__(self, module):
        self.module = module
        self.t0 = time.perf_counter()
        self.packets: list[Packet] = []
        self.pairer = Pairer()
        self.cond = threading.Condition()

    def clock(self) -> float:
        return time.perf_counter() - self.t0

    def received(self, p: Packet) -> None:
        """A transport's callback, from its own thread."""
        with self.cond:
            self.packets.append(p)
            self.pairer.add(len(self.packets) - 1, self.module.role(p))
            self.cond.notify_all()

    def sent(self, p: Packet) -> int:
        with self.cond:
            self.packets.append(p)
            self.pairer.add(len(self.packets) - 1, self.module.role(p))
            return len(self.packets) - 1

    def reply_t(self, request: int, deadline: float) -> float:
        """When the reply to the replay's packet `request` came, waiting for it until `deadline`; the deadline if it
        did not come."""
        with self.cond:
            while request not in self.pairer.answers and self.clock() < deadline:
                self.cond.wait(deadline - self.clock())
            answer = self.pairer.answers.get(request)
            return self.packets[answer].t if answer is not None else deadline

    def wait_until(self, t: float) -> None:
        while (left := t - self.clock()) > 0:
            time.sleep(left)


def replay(rec: Recording, host: str, client: str) -> Replayed:
    """Send the recording's packets to the robot's wire at `host`, from `client`, as the SDK sent them (one worker per
    SDK thread), and collect what comes back."""
    module = protocol(rec.meta.robot)
    roles = [module.role(p) for p in rec.packets]
    answers = pair(roles)
    sent = [i for i, p in enumerate(rec.packets) if p.to == ROBOT]
    plan = anchors(rec, roles, answers)
    latency = {k: rec.packets[answers[i]].t - rec.packets[i].t for k, i in enumerate(sent) if i in answers}
    live = _Live(module)
    at: list[int | None] = [None] * len(sent)  # each sent packet's index in the replay, once sent
    gone = [threading.Event() for _ in sent]
    failed: list[BaseException] = []
    threads: dict[str, list[int]] = {}
    for k, i in enumerate(sent):
        threads.setdefault(roles[i].thread, []).append(k)
    transport = module.Transport(host, client, live.clock, live.received)

    def run(ks: list[int]) -> None:
        try:
            for k in ks:
                a = plan[k]
                base = 0.0
                if a.after is not None:
                    while not gone[a.after].wait(0.1):  # sent first by another thread
                        if failed:
                            return
                    then = live.packets[at[a.after]].t
                    base = then
                    if a.reply:
                        base = live.reply_t(at[a.after], then + latency[a.after] + WAIT_S)
                live.wait_until(base + a.gap)
                if failed:
                    return
                p = rec.packets[sent[k]]
                with live.cond:  # stamped and sent together, so a quick reply cannot come before its request
                    at[k] = live.sent(Packet(live.clock(), ROBOT, p.ch, p.text, p.data, pictures=p.pictures))
                    transport.send(p)
                gone[k].set()
        except BaseException as e:  # raised again below, once the other workers stop
            failed.append(e)

    try:
        workers = [threading.Thread(target=run, args=(ks,), daemon=True) for ks in threads.values()]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        if failed:
            raise failed[0]
        if sent:  # every reply, then as long past the last packet sent as the recording went on, and a little more
            for k, wait in latency.items():
                live.reply_t(at[k], live.packets[at[k]].t + wait + WAIT_S)
            live.wait_until(max(live.packets[n].t for n in at) + rec.duration - rec.packets[sent[-1]].t + TAIL_S)
    finally:
        transport.close()
    with live.cond:
        order = sorted(range(len(live.packets)), key=lambda n: live.packets[n].t)
        where = {n: m for m, n in enumerate(order)}
        return Replayed([live.packets[n] for n in order], [where[n] for n in at])


def start_case(start: Start, robot: str, last_s: float = 0.0):
    """The case a recording starts from, with the robot and its options, lasting at least `last_s`."""
    from ..core.pairs import case_for
    from ..core.case_arg import CaseArg

    case = case_for(CaseArg.from_root(start.case).source, robot)  # a relative path is the repository's
    return case.model_copy(update={
        "robot": case.robot.model_copy(update={"options": {**case.robot.options, **start.options}}),
        "limit_s": max(case.limit(), last_s)})


@contextmanager
def served(robot: str, start: Start, host: str, last_s: float, wire=None):
    """RTB serving `start` with `robot` and its wire at `host` (or `wire`, already bound there) for at least `last_s`,
    as `python -m rtb.trial` does; yields the bridge's endpoint, and the episode ends when this exits. A robot on the real-time host
    is refused by name: its maker's own program answers, in the robot's own container, at the robot's address on the
    episode's network, where no replay reaches it yet (a follow-up: the replay's client on that network, as a sealed
    agent's is)."""
    from ..core.bridge import serving
    from ..core.categories import has_camera
    from ..engines import plant_factory
    from ..kits.wire import realtime, wire_for

    if realtime(robot) is not None:
        raise ValueError(f"{robot} runs on the real-time host, where its maker's own program answers in the robot's own "
                         "container: RTB can't serve it for a replay yet (rtb/conform/replay.py's `served`)")
    case = start_case(start, robot, last_s)
    camera = has_camera(case)  # a robot with a camera needs its frames, as `python -m rtb.trial` draws them
    plant = plant_factory(case, render=camera)()
    try:
        with serving(plant, case, start.seed, wire=wire or wire_for(robot, host)) as endpoint:
            yield endpoint
    finally:
        plant.close()
