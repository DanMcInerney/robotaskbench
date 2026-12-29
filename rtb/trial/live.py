"""A trial's episode, live: the world in real time, and its solvers outside it.

A solver drives its robot by the robot's own interface (rtb/kits/wire.py) and asks the world that judges it by its task
channel (channel.py). The world never waits for either: what has come is read between two ticks. Nothing a solver is
told says whether it has succeeded: it must know that itself, and close its task.

The clock starts at the first word on a channel or a wire, which the trial's owner gives as it launches the solver: a
solver's start-up is charged, and building the world is not. A robot with a computer of its own booted on the wall
clock and can't be held still, so its world starts at once.

Once the last side's part is over the result is saved, and the world answers for `linger_s` more: a solver knows what it
spent only when its work is done, and its close may come late."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path

from ..core import aside, lifeline, requests
from ..core.agents import AGENTS
from ..core.case import Case
from ..core.episode import Driver, Episode, drive
from ..core.plant import Plant
from ..core.recorder import write_result
from ..core.runner import HOUSE_LEVELS, looks_for, seated
from ..core.side import Judging, Side
from ..core.usage import Usage
from ..kits.wire import Wire, relayed
from .channel import Channel, ready, refusal, serve

UNREAD = 32  # of a side's radio messages, and of its signals


class Solver(Driver):
    """A side's solver, which the world knows by its channel and its wire."""

    closes = True

    def __init__(self, live: Live, side: Side, channel: Channel, wire):
        self.live, self.own, self.entity, self.channel, self.wire = live, side, side.entity, channel, wire
        self.spoke = False  # on its channel
        self.inbox: deque[dict] = deque(maxlen=UNREAD)

    def serve(self, ep: Episode) -> None:
        if self.wire is not None:
            if self.own.ended and not self.wire.is_cut:
                self.wire.cut()
            self.wire.receive(ep, ep.plant)

    def after_tick(self, ep: Episode) -> None:
        if ep.radio is not None:
            self.inbox.extend({"from": sent["from"], "text": sent["payload"]} for sent in self.own.obs.get("radio", ()))
        if self.wire is not None:
            self.wire.send(ep, ep.plant)
        if isinstance(self.own.phase, Judging) and self.own.phase.complete(ep.t):
            self.live.answer()  # what was asked in this task's window is not the next task's
            if self.wire is not None:
                self.wire.receive(ep, ep.plant)

    def reply(self, request: requests.Request) -> dict:
        side, ep = self.own, self.live.ep
        if isinstance(request, requests.Start):
            return {"ok": True}
        self.spoke = True
        match request:
            case requests.Status():
                over = {"t": ep.t, "over": side.ended or side.over}
                if not side.case.tasks:
                    return {**over, "limit_s": side.limit_s}
                return {**over, "limit_s": round(side.leg_t0 + side.leg_limit_s, 3), "task": self.given()}
            case requests.AskTask():
                return {"ok": True, **self.given()}
            case requests.Radio(text):
                if ep.radio is None or side.ended or side.over:
                    return refusal("radio unavailable")
                if text is not None:
                    return side.command({"verb": "radio_send", "payload": text})
                messages = list(self.inbox)
                self.inbox.clear()
                return {"ok": True, "messages": messages}
            case requests.Spent():
                side.usage = request.usage()
                self.live.amend(self, cost=side.usage.block())
                return {"ok": True}
            case requests.Signal():
                told = {"kind": request.kind, "retry_after_s": request.retry_after_s, "provider": request.provider,
                        "detail": request.detail, "fatal": False, "requested_fatal": request.fatal,
                        "source": "task_channel", "t_s": round(ep.t, 3)}
                if len(side.signals) < UNREAD:
                    side.signals.append(told)
                    self.live.amend(self, upstream_signals=list(side.signals))
                return {"ok": True, "signal": told}  # `rtb-task` prints it, and the run hears it there (signals.py)
        reply = side.send(request)
        if side.late_close_t is not None:
            self.live.amend(self, client_closed_late_t=side.late_close_t)
        return reply

    def given(self) -> dict:
        directions = self.own.legs[self.own.leg].brief.directions
        return {**self.own.task(), **({"directions": directions} if directions else {})}


class Live:
    def __init__(self, ep: Episode, out_dir: Path | None):
        self.ep, self.out_dir = ep, out_dir
        self.solvers: list[Solver] = []
        self.result: dict | None = None  # once it is saved

    def answer(self, until: float = 0.0) -> None:
        """Answer every solver until the wall's clock reads `until`; what is here already is answered either way."""
        serve({solver.channel: solver.reply for solver in self.solvers}, self.ep.pacer, until)

    def first_word(self, within_s: float, stop: threading.Event) -> bool:
        ends = time.monotonic() + within_s
        while time.monotonic() < ends and not stop.is_set():
            if (ready([solver.channel for solver in self.solvers], 0.05) is not None
                    or any(solver.wire is not None and solver.wire.waiting() for solver in self.solvers)):
                return True
        return False

    def part(self, result: dict, solver: Solver) -> dict:
        return result["sides"][solver.entity] if self.ep.case.is_multi_robot else result

    def amend(self, solver: Solver, **told) -> None:
        """What a solver says once the result is saved is saved in it."""
        if self.result is not None:
            self.part(self.result, solver).update(told)
            if self.out_dir is not None:
                write_result(self.result, self.out_dir)


def play(plant: Plant, case: Case, seed: int, *, tasks: Mapping[str, str], wires: Mapping[str, Wire] = {},
         house: Mapping[str, str] = {}, out_dir: Path | None = None, control_dt: float = 0.05,
         first_word_s: float = 300.0, linger_s: float = 5.0, on_ready: Callable[[], None] = lambda: None,
         stop: threading.Event | None = None) -> dict:
    """Play the case once and return its result (`Episode.result`), with each solver's `client_*` fields.

    Each side is a solver's, with its channel's path in `tasks` and its robot's wire, or the house's, at the level in
    `house`. `on_ready` is called once every solver can connect. `stop`, once set, ends the episode as its owner's."""
    stop = stop or threading.Event()
    case = relayed(case, sealed=True, house=tuple(house))
    views = {view.robot.entity: view for view in case.sides()}
    if sorted([*tasks, *house]) != sorted(views) or not set(wires) <= set(tasks):
        raise ValueError(f"{case.id}: each of {sorted(views)} is a solver's, with a task channel, or the house's: got "
                         f"channels for {sorted(tasks)}, wires for {sorted(wires)} and the house for {sorted(house)}")
    agents = {entity: AGENTS[HOUSE_LEVELS[level]]() for entity, level in house.items()}
    channels: list[Channel] = []
    ep = None
    try:
        for entity, wire in wires.items():
            if not wire.attach_after_reset:
                wire.attach(plant, entity)
        ep = Episode(plant, case, seed, clock="realtime", control_dt=control_dt, out_dir=out_dir, label="agent",
                     looks_for=looks_for(agents, views))
        live = Live(ep, out_dir)
        for entity, path in tasks.items():
            channels.append(Channel(path))
            live.solvers.append(Solver(live, ep.sides[entity], channels[-1], wires.get(entity)))
        for entity, wire in wires.items():
            if wire.attach_after_reset:
                wire.attach(plant, entity)
            ep.sides[entity].commands_logged = wire.logs_commands
        if wires:
            plant.pace(lambda s: ep.pacer.sync(s, lead_s=control_dt))
        drivers = {solver.entity: solver for solver in live.solvers}
        for entity, agent in agents.items():
            ep.sides[entity].usage = Usage.scripted()
            drivers[entity] = seated(ep, views[entity], agent, stop_on_success=not case.is_multi_robot)

        plant.before_ready()
        on_ready()
        begun = plant.on_wall_clock or not live.solvers or live.first_word(first_word_s, stop)
        ep.pacer.start()
        if begun:
            lead_s = 0.0 if plant.on_wall_clock else control_dt
            drive(ep, *(drivers[entity] for entity in ep.sides), stop=stop.is_set,
                  between=lambda: live.answer(ep.t + lead_s), on_task=lambda side: _tell(ep, out_dir, "running", side),
                  on_settling=lambda: _tell(ep, out_dir, "settling"))
            for wire in wires.values():  # a match ends with no window after it
                if not wire.is_cut:
                    wire.cut()
            aside.finish()
        elif stop.is_set():
            ep.stop()

        result = ep.result(*("solver" if entity in tasks else drivers[entity].agent.name for entity in ep.sides))
        for solver in live.solvers:
            late = solver.own.late_close_t
            live.part(result, solver).update(client_connected=solver.spoke, client_closed_t=solver.own.closed_t,
                                             **({} if late is None else {"client_closed_late_t": late}))
        ep.save(result, out_dir)
        live.result = result
        ends = ep.pacer.wall_s() + linger_s
        while (begun and ep.pacer.wall_s() < ends and not stop.is_set()
               and any(solver.own.closed_t is None and solver.own.late_close_t is None for solver in live.solvers)):
            live.answer(ep.pacer.wall_s() + 0.1)
    finally:
        for channel in channels:
            channel.close()
        if ep is not None:
            ep.close()
    return result


def _tell(ep: Episode, out_dir: Path | None, state: str, side: Side | None = None) -> None:
    """A later task given, or the last over, in the trial's events (lifeline.py)."""
    if out_dir is not None:
        more = {} if side is None else {"k": side.leg + 1, **({"side": side.entity} if ep.case.is_multi_robot else {})}
        aside.later(lifeline.append, out_dir, "world", state, at=round(time.time(), 3), t=round(ep.t, 3), **more)
