"""The clock owner of a robot's firmware: `ClockGroup`. A firmware is
a **tick participant** (`TickParticipant`, added with `add_tick`; rtb/hosts/firmware.py is the world's side of one): the
group takes it through the simulation one physics step at a time (`advance`), and the kit steps the physics after each.
The Crazyflie's is the one in the tree, alone on its clock (rtb/robots/crazyflie/drone.py's `Drone`, the design's PR C).

A robot with a computer runs on the real-time host (rtb/hosts/realtime), on the wall's clock, and its firmware, where it
has one (the TurtleBot3's OpenCR), is ticked by the world there.

**The tick** (`tick(t, t + step_ns, rx)`): the firmware's tick over (t, t + step_ns]. `rx` is what reached the
firmware's links by the tick's end, and the group has no links, so it is `{}`; the tick returns what it sent on them,
and a firmware alone on its clock sends nothing the group carries: anything returned fails loudly. A firmware's start and
end are the kit's: it starts the process and stops it. Tick participants tick in the order added.

**Each step's order**, once: the pace (below), then the ticks, then the kit's physics step.

**Two origins.** `t0_ns` is the steps' origin. `pace` counts from the episode's 0, which a kit whose robot boots before
the episode sets with `set_episode` when the boot is done; until then it is `t0_ns`.

**Pacing** (`pace(sync)`): `sync(s)` (`Plant.pace`'s callable, rtb/core/clock.py's `Pacer.sync`) returns at the moment
simulated time s, from the episode's 0, is served. The group paces each step at its start t, before the ticks, so a
firmware alone on its clock (the Crazyflie's, over the wire) is paced every step. Pacing never goes back to a moment
passed, which would count the turns since as the clock's lag.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum, auto
from typing import Protocol

from ..moves import no_move, refused

Stamped = dict[int, list[tuple[int, bytes]]]  # by link id: (stamp ns, bytes), in order


class TickParticipant(Protocol):
    """A firmware on the group's clock, ticked at each step."""

    name: str

    def tick(self, t0_ns: int, t1_ns: int, rx: Stamped) -> Stamped:
        """Its tick over (t0_ns, t1_ns]; `rx` is empty (the group has no links), and so is what it returns."""


class ClockPhase(Enum):
    """The group's origins (the module's text): NEW, with no origin yet; STARTED, the steps' origin set (`set_origin`
    or `start`) and `pace` counting from it; EPISODE, the episode's 0 set apart from it (`set_episode`), and `pace`
    counting from that."""

    NEW = auto()
    STARTED = auto()
    EPISODE = auto()


_NEXT: dict[ClockPhase, frozenset[ClockPhase]] = {
    ClockPhase.NEW: frozenset({ClockPhase.STARTED}),
    ClockPhase.STARTED: frozenset({ClockPhase.EPISODE}),
    ClockPhase.EPISODE: frozenset(),
}
_NEW = ClockPhase.NEW  # read by each step's check, one global load


class Pacing(Enum):
    """Whether the group paces its steps: FREE until `pace`, PACED after (the module's text)."""

    FREE = auto()
    PACED = auto()


class StepHalf(Enum):
    """Whether a step is in its two halves (`ClockGroup.begin`, `finish`): IDLE, or BEGUN until it is finished."""

    IDLE = auto()
    BEGUN = auto()


_IDLE, _BEGUN = StepHalf.IDLE, StepHalf.BEGUN  # read by each step's check, one global load


class ClockGroup:
    """The tick participants on one robot's clock, and the pace of its steps on the wall clock.

    Its origins are `phase` (`ClockPhase`), moved by `_to`: NEW, then STARTED (`set_origin`, or `start`, which sets 0
    where the kit set none), then EPISODE (`set_episode`, once). `t0_ns` is the steps' origin and `_pace_from_ns` what
    `pace` counts from, each written at the move that sets it: through STARTED `_pace_from_ns` restates `t0_ns`, so each
    step reads the one it needs and asks no phase. A step asked in NEW, or a second origin or episode's 0, is refused.
    Its pacing is `_sync`, the sync `pace` gave it, or None while it is free: one move, made by `pace` once. `pacing`
    (`Pacing`) is derived from it for `pace`'s refusal to name, and nothing else. A step in two halves is `half`
    (`StepHalf`): BEGUN at `begin`, IDLE again at `finish`, each a plain assignment on the step's path; `advance` and
    `begin` are refused while BEGUN, `finish` while IDLE."""

    def __init__(self, step_ns: int):
        self.step_ns = step_ns
        self.ticks: list[TickParticipant] = []  # in tick order
        self.phase = ClockPhase.NEW
        self.t0_ns = 0  # the steps' origin, 0 unless the kit sets it: fixed at the move to STARTED
        self._pace_from_ns = 0  # what `pace` counts from: the steps' origin, then the episode's 0
        self.step = 0  # the physics step being served, or the last one served
        self._sync: Callable[[float], None] | None = None
        self._next = 0  # the physics step `advance` serves next
        self.half = _IDLE  # the class's text

    def _to(self, new: ClockPhase) -> None:
        if new not in _NEXT[self.phase]:
            raise no_move("ClockGroup", self.phase, new)
        self.phase = new

    @property
    def pacing(self) -> Pacing:
        return Pacing.FREE if self._sync is None else Pacing.PACED

    # ---------------------------------------------------------------- registration
    def add_tick(self, participant: TickParticipant) -> None:
        """A tick participant; they tick in the order added."""
        self.ticks.append(participant)

    def pace(self, sync: Callable[[float], None]) -> None:
        """Pace each step on the wall clock (the module's text)."""
        if self._sync is not None:
            raise refused("ClockGroup", "pace", self.pacing)
        self._sync = sync

    # ---------------------------------------------------------------- the phases
    def set_origin(self, t0_ns: int) -> None:
        """The steps' origin (step 0's start), set by the kit that reaches it; only once. It is the episode's 0 too,
        unless the kit sets that apart (`set_episode`)."""
        if self.phase is not ClockPhase.NEW:
            raise refused("ClockGroup", "set_origin", self.phase)
        self.t0_ns = self._pace_from_ns = t0_ns
        self._to(ClockPhase.STARTED)

    def set_episode(self, t_ns: int) -> None:
        """The episode's 0 for `pace`, set once by a kit whose robot boots before the episode, when the boot is done."""
        if self.phase is not ClockPhase.STARTED:
            raise refused("ClockGroup", "set_episode", self.phase)
        self._pace_from_ns = t_ns
        self._to(ClockPhase.EPISODE)

    def start(self) -> None:
        """The steps' origin is 0 unless the kit has set it."""
        if self.phase is ClockPhase.NEW:
            self._to(ClockPhase.STARTED)

    def advance(self, step: int) -> None:
        """Physics step `step`, which must be the group's next: its pace, then each firmware's tick over it."""
        if self.half is _BEGUN:
            raise refused("ClockGroup", "advance", _BEGUN)
        if self.phase is _NEW:
            raise refused("ClockGroup", "advance", self.phase)
        t, end = self._enter(step)
        for p in self.ticks:
            self._sent(p, p.tick(t, end, {}))
        self._next += 1

    def begin(self, step: int) -> None:
        """`advance` in two halves, for a group whose one participant's tick has two (`begin`, `end`: a firmware set
        going, then waited for), so the world can set another robot's going between them: its pace, then the tick
        begun. `finish` ends it."""
        if len(self.ticks) != 1:
            raise RuntimeError(f"a step in two halves is for a group of one tick participant, not {len(self.ticks)}")
        if self.half is _BEGUN:
            raise refused("ClockGroup", "begin", _BEGUN)
        if self.phase is _NEW:
            raise refused("ClockGroup", "begin", self.phase)
        t, end = self._enter(step)
        self.ticks[0].begin(t, end, {})
        self.half = _BEGUN

    def finish(self) -> None:
        """The step `begin` began: its tick ended."""
        if self.half is _IDLE:
            raise refused("ClockGroup", "finish", _IDLE)
        self.half = _IDLE
        self._sent(self.ticks[0], self.ticks[0].end())
        self._next += 1

    def _enter(self, step: int) -> tuple[int, int]:
        if step != self._next:
            raise RuntimeError(f"physics step {step} asked of the clock, whose next step is {self._next}")
        self.step = step
        t = self.t0_ns + step * self.step_ns
        if self._sync is not None and self.ticks:
            self._sync((t - self._pace_from_ns) / 1e9)
        return t, t + self.step_ns

    @staticmethod
    def _sent(p: TickParticipant, sent: Stamped) -> None:
        if sent:
            raise RuntimeError(f"{p.name} sent on links {sorted(sent)}, and the group has none")
