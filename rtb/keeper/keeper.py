"""The keeper's state: which trials have room on the machine, which wait, which boot, and what each one's end teaches.
All of it is in memory and changes under one lock. Nothing here asks Docker or reads the machine: `look` is told it.

- **Room goes in the order asked.** A trial waits until it fits beside those that have room and those that asked before
  it, so small trials don't starve a large one.
- **A trial boots off the worlds' cores.** A world's start takes two CPUs or more, which on the worlds' cores made
  running worlds late (measured: 83 to 362 ms). Boots go together as far as what they use fits the rest's CPUs; one alone
  always may."""

from __future__ import annotations

import math
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

from . import placing, room, target as targets
from .kinds import Kinds
from .room import Ask, Held, Machine, Use

# A trial is counted to use what it used in all but its busiest seconds. The worlds' headroom (placing.py) covers a lone
# busy second (measured: one of 2.3 CPUs among 170 of 0.45)
AT_ITS_BUSIEST = 0.95
LIVE_CPU_SAMPLES = 10  # seconds up, from which its median counts: a start's burst is not in it
LIVE_CPU_P95_SAMPLES = 60  # and from which AT_ITS_BUSIEST does: a start's burst of up to 3 s is then past it
GONE_LOOK_S = 0.2  # a trial whose owner gave up holds back those behind it for this long at most
SHORT_FRESH_S = 8.0  # a run asks again within 5 s (rtb/bench/wire.py's RENEW_S)
FRAME_FRESH_S = 2.0  # a renderer reports once a second, and may go without a last report
NOTHING = Use(0.0, 0.0, 0.0, box_cpus=0.0, box_memory_gb=0.0)
# What a boot uses. Measured of each robot's, alone: 0.5 to 1.5 on the mean, and 2 to 4 for its busiest half second,
# which boots at once seldom share
BOOT_CPUS = 1.5


class State(StrEnum):
    WAITING = "Waiting"
    ADMITTED = "Admitted"
    BOOTING = "Booting"  # again, where a boot failed, even one whose robots were up
    UP = "Up"
    ENDED = "Ended"


@dataclass
class Trial:
    ident: str
    ask: Ask
    state: State
    since: float  # when it came to its state
    ended: targets.What | None = None
    taken_gb: float = 0.0
    used: Use = NOTHING  # the most seen, each figure by itself
    owner: str | None = None  # its owner's own name for it
    seconds: list = field(default_factory=list)  # (world_cpus, robot_cpus, box_cpus) of each second it was up
    live_cpus: tuple[float, float, float] | None = None  # what it uses now, from LIVE_CPU_SAMPLES on


class NoSuchTrial(KeyError):
    """The keeper doesn't hold this trial: never admitted here, or gone."""


class Keeper:
    """The machine's state. `clock`: monotonic seconds."""

    def __init__(self, kinds: Kinds, clock: Callable[[], float] = time.monotonic):
        self.kinds, self.clock = kinds, clock
        self.changed = threading.Condition()
        self.trials: dict[str, Trial] = {}  # in the order asked
        self.machine: Machine | None = None
        self._frames: dict[str, deque[tuple[float, float]]] = {}  # device -> (report time, frame share)
        self._short: dict[str, tuple[float, str]] = {}  # kind -> when a run last wanted more than fit, and why not
        # A bad spell is not carried over: a keeper starts no lower than any other
        self.target = targets.Target(max(targets.START, kinds.share()))

    # ------------------------------------------------------------------------------------------- the machine, told
    def look(self, machine: Machine) -> None:
        with self.changed:
            self.machine = replace(machine, target=self.target.share)
            self.changed.notify_all()

    def held_back(self, kind: str, why: str | None) -> None:
        """What a run was last told: why no more of `kind` fits now, or None where all it wants does."""
        with self.changed:
            if why is None:
                self._short.pop(kind, None)
            else:
                self._short[kind] = self.clock(), why

    def frames(self, device: str, share: float) -> None:
        """A renderer's live latency. It only defers the next trial, and is never learned as a drawing cost."""
        if not 0 < share < math.inf:
            return
        with self.changed:
            if any(t.ask.device == device and t.state is State.UP for t in self.trials.values()):
                self._frames.setdefault(device, deque(maxlen=2)).append((self.clock(), share))
                self.changed.notify_all()

    def _frame_share(self, trial: Trial) -> float:
        device = trial.ask.device
        if trial.state is not State.UP or not device or device not in self._frames:
            return 0.
        reports = self._frames[device]
        latest = reports[-1][0]
        if self.clock() - latest >= FRAME_FRESH_S:
            return 0.
        # One good report between bad ones is no recovery. A report before a gap, or before this trial, doesn't count
        return max((share for when, share in reports
                    if trial.since <= when and latest - when < FRAME_FRESH_S), default=0.)

    def measured(self, ident: str, *, world_cpus: float, robot_cpus: float, memory_gb: float, taken_gb: float,
                 box_cpus: float = 0.0, box_memory_gb: float = 0.0) -> None:
        """What a trial's containers used over the last second, and the memory they hold now."""
        with self.changed:
            trial = self.trials.get(ident)
            if trial is None:
                return
            trial.taken_gb = taken_gb
            seen = Use(world_cpus, robot_cpus, memory_gb, box_cpus=box_cpus, box_memory_gb=box_memory_gb)
            if trial.state not in (State.ADMITTED, State.BOOTING):
                trial.used = _most(trial.used, seen)
            if trial.state is State.UP:
                trial.seconds.append((world_cpus, robot_cpus, box_cpus))
                n = len(trial.seconds)
                if n >= LIVE_CPU_SAMPLES:
                    pick = _at_its_busiest if n >= LIVE_CPU_P95_SAMPLES else statistics.median_low
                    trial.live_cpus = (
                        pick([second[0] for second in trial.seconds]),
                        pick([second[1] for second in trial.seconds]),
                        statistics.fmean(second[2] for second in trial.seconds),
                    )

    # ------------------------------------------------------------------------------------------- a trial's moves
    def _to(self, trial: Trial, state: State) -> None:
        if trial.state is State.ENDED:
            raise RuntimeError(f"the trial {trial.ident} has ended")
        trial.state, trial.since = state, self.clock()
        self.changed.notify_all()

    def held(self, before: Trial | None = None) -> list[Held]:
        """The trials that have room; with `before`, also those that wait and asked before it."""
        held, ahead = [], before is not None
        with self.changed:
            for trial in self.trials.values():
                if trial is before:
                    ahead = False
                elif ahead or trial.state is not State.WAITING:
                    held.append(self._priced(trial))
        return held

    def asked(self) -> list[Held]:
        with self.changed:
            return [self._priced(trial) for trial in self.trials.values()]

    def _price(self, ask: Ask) -> Ask:
        """`ask` at what its cameras and its solver were measured at. A solver with no trial over yet counts at the
        most its trials here use now: with a whole CPU held for each, a run's first trials left half a machine idle."""
        ask = self.kinds.priced(ask)
        live = [t.live_cpus[2] / len(t.ask.boxes) for t in self.trials.values()
                if t.live_cpus and t.ask.boxes and t.ask.solver == ask.solver]
        if live and ask.solver and ask.use.box_cpus == math.inf:
            ask = replace(ask, use=replace(ask.use, box_cpus=max(live) * len(ask.boxes)))
        return ask

    def _live_ask(self, trial: Trial) -> Ask:
        """What a trial that has been up a while is counted at: what its kind used, or more where it uses more now. One
        of a kind never measured is counted at what it uses, and no longer at the most it may."""
        ask = self._price(trial.ask)
        if trial.live_cpus is None or trial.state not in (State.UP, State.ENDED):
            return ask
        world, robot, box = trial.live_cpus
        use = ask.use
        if use.box_cpus < math.inf:
            box = max(use.box_cpus, box)
        if use.trials:
            world, robot = max(use.world_cpus, world), max(use.robot_cpus, robot)
        else:
            use = replace(use, memory_gb=trial.used.memory_gb)
        return replace(ask, draw_measured=ask.draw_measured or self._frame_share(trial) > 0.0, use=replace(
            use, world_cpus=world, robot_cpus=robot, box_cpus=box, trials=max(use.trials, 1)))

    def _priced(self, trial: Trial) -> Held:
        return Held(self._live_ask(trial), trial.taken_gb, self._frame_share(trial))

    def admit(self, ident: str, ask: Ask, say: Callable[[str], None] = lambda why: None,
              stop: Callable[[], bool] = lambda: False, owner: str | None = None) -> bool:
        """Wait until the trial `ident` fits. False where `stop` said to give up. `say` hears each new reason it
        waits."""
        with self.changed:
            trial = self.trials[ident] = Trial(ident, ask, State.WAITING, self.clock(), owner=owner)
            said = None
            while True:
                if stop():
                    del self.trials[ident]
                    self.changed.notify_all()
                    return False
                trial.ask = self._price(ask)  # a trial that ended meanwhile may have changed it
                why = "the keeper has not looked at the machine yet" if self.machine is None else (
                    room.fits(trial.ask, self.held(before=trial), self.machine))
                if why is None:
                    self._to(trial, State.ADMITTED)
                    return True
                if why != said:
                    said = why
                    say(why)
                self.changed.wait(GONE_LOOK_S)

    def resume(self, ident: str, ask: Ask, owner: str | None = None, booting: bool = False) -> None:
        """A trial that runs already and whose owner is back. A keeper that didn't admit it gives it its room at once;
        otherwise nothing changes."""
        with self.changed:
            if ident not in self.trials:
                self.trials[ident] = Trial(ident, ask, State.BOOTING, self.clock(), owner=owner)
                if not booting:
                    self.up(ident)
            self.changed.notify_all()

    def boot(self, ident: str, stop: Callable[[], bool] = lambda: False) -> bool:
        """Wait for the trial's turn to boot. False where `stop` said to give up."""
        with self.changed:
            trial = self._trial(ident)
            while not stop():
                if self._may_boot(trial):
                    self._to(trial, State.BOOTING)
                    return True
                self.changed.wait(1.0)
            return False

    def _may_boot(self, trial: Trial) -> bool:
        booting = [t for t in self.trials.values() if t.state is State.BOOTING and t is not trial]
        if trial.ask.device and not self._may_draw(trial, [t for t in booting if t.ask.device == trial.ask.device]):
            return False
        return not booting or self._boots_fit(len(booting) + 1)

    def _may_draw(self, trial: Trial, booting: list[Trial]) -> bool:
        """Whether the trial's device can take its cameras now, beside those of `booting` there."""
        ask, others = self.kinds.priced(trial.ask), [self.kinds.priced(t.ask) for t in booting]
        # Cameras never measured boot one at a time on a device
        if trial.ask.use.draw_s and others and not all(a.draw_measured for a in [ask, *others]):
            return False
        # Its admission was a forecast: what draws now is looked at again
        up = [t for t in self.trials.values()
              if t.state is State.UP and t is not trial and t.ask.device == trial.ask.device]
        live = [self._priced(t) for t in up]
        if room.frame_wait(ask, live, pending_draw=sum(map(room.frame_need, others))) is not None:
            return False
        # The renderer needs one window to report the last trial's stream before the next starts
        fresh = any(self.clock() - t.since < FRAME_FRESH_S for t in up)
        return not (fresh and len(up) > 1 and any(h.frame_share for h in live))

    def _boots_fit(self, boots: int) -> bool:
        """Whether so many boots at once fit the CPUs that the trials that are up leave of the rest."""
        sets = self.layout()
        if sets is None:
            return False
        up = [self._live_ask(t) for t in self.trials.values() if t.state in (State.UP, State.ENDED)]
        return BOOT_CPUS * boots <= len(sets.rest) - room.rest_cpus(up) + 1e-9

    def booting(self, ident: str) -> bool:
        """Whether its world still runs on the rest's CPUs: it has room and isn't up."""
        with self.changed:
            trial = self.trials.get(ident)
            return trial is not None and trial.state in (State.ADMITTED, State.BOOTING)

    def up(self, ident: str) -> None:
        """The trial's boot is over. Said again of a trial that is up, it changes nothing."""
        with self.changed:
            trial = self._trial(ident)
            if trial.state is not State.UP:
                self._to(trial, State.UP)

    def ended(self, ident: str, what: targets.What, draw_s: float | None = None) -> str | None:
        """Count a trial's end, once. Its CPUs and memory count only if the trial did; its camera's cost and misses
        count for a void too. Returns why its figures were not written, if they weren't."""
        with self.changed:
            trial = self._trial(ident)
            if trial.ended is what:
                return None
            was_up = trial.state is State.UP
            up = [self._live_ask(t) for t in self.trials.values() if t.state is State.UP]
            self._to(trial, State.ENDED)
            trial.ended = what
            if not was_up or self.kinds.recorded(trial.ask, ident):
                return None
            full = self.machine is not None and room.past_target([*up, self._live_ask(trial)], self.machine)
            self.target = targets.moved(self.target, what, self.clock(), full)
            used = None
            if what is targets.What.COUNTED and trial.seconds and trial.used.memory_gb and trial.used.world_cpus:
                world, robot = (_at_its_busiest([second[i] for second in trial.seconds]) for i in (0, 1))
                box = statistics.fmean(second[2] for second in trial.seconds)
                used = Use(
                    world_cpus=world, robot_cpus=robot, memory_gb=trial.used.memory_gb,
                    box_cpus=box, box_memory_gb=trial.used.box_memory_gb)
            return self.kinds.add(trial.ask.kind, used, device=trial.ask.device, draw_s=draw_s,
                                  what=what, trial=ident, solver=trial.ask.solver,
                                  boxes=len(trial.ask.boxes), share=self.target.share)

    def gone(self, ident: str) -> None:
        with self.changed:
            self.trials.pop(ident, None)
            self.changed.notify_all()

    def _trial(self, ident: str) -> Trial:
        try:
            return self.trials[ident]
        except KeyError:
            raise NoSuchTrial(ident) from None

    # ------------------------------------------------------------------------------------------- what it says
    def layout(self) -> placing.Layout | None:
        """Where the trials that have room run now; None before the first look at the machine."""
        with self.changed:
            if self.machine is None:
                return None
            return room.running([self._live_ask(t) for t in self.trials.values()
                                 if t.state is not State.WAITING], self.machine)

    def laid(self, stop: Callable[[], bool] = lambda: False) -> placing.Layout | None:
        """`layout`, once there is one: a keeper just started may be asked before its first look."""
        with self.changed:
            while self.machine is None:
                if stop():
                    return None
                self.changed.wait(GONE_LOOK_S)
            return self.layout()

    def status(self) -> dict:
        with self.changed:
            sets = self.layout()
            return {"target": self.target.share,
                    "frame_share": {t.ask.device: share for t in self.trials.values()
                                    if (share := self._frame_share(t))},
                    "trials": [{"id": t.ident, "kind": t.ask.kind, "state": t.state, "owner": t.owner}
                               for t in self.trials.values()],
                    "held_back": {kind: why for kind, (at, why) in self._short.items()
                                  if self.clock() - at <= SHORT_FRESH_S},
                    "kinds": {kind: use.trials for kind in self.kinds.seen if (use := self.kinds.use(kind))},
                    "layout": None if sets is None else {"worlds": list(sets.worlds), "rest": list(sets.rest),
                                                         "interrupts": list(sets.interrupts)}}


def _most(a: Use, b: Use) -> Use:
    return Use(max(a.world_cpus, b.world_cpus), max(a.robot_cpus, b.robot_cpus), max(a.memory_gb, b.memory_gb),
               box_cpus=max(a.box_cpus, b.box_cpus), box_memory_gb=max(a.box_memory_gb, b.box_memory_gb))


def _at_its_busiest(seconds: list[float]) -> float:
    if not seconds:
        return 0.0
    ordered = sorted(seconds)
    return ordered[max(0, math.ceil(AT_ITS_BUSIEST * len(ordered)) - 1)]
