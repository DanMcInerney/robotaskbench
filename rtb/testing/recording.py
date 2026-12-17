"""How `rtb dev baseline` makes its runs: as many at once as this machine safely can (30 November 2026).

A recording is of one pair or of many (`Pair`), each a run of every seed. Its phases come in this order, and no other
(`_NEXT`), and a later one begins only once no run is under way:

1. `Preparing`: every image a robot of its pairs needs is made, the world's and each robot's
   (rtb/hosts/realtime/lane.py's `image`). Nothing runs, and no file is written. Each file written changes the tree,
   and no image may be made under a changed tree's name (rtb/install/images.py's `Changed`). Until 30 November 2026 a
   robot's image was made when its first pair's turn came, after the pairs before it were written: in one process
   that recorded LeKiwi's and then the Microduck's, all of the Microduck's failed. A robot whose image can't be made
   fails its own pairs, and the others go on. With no robot that needs one, Docker isn't asked for anything.
2. `Lockstep`: each run of a robot that runs in this process's engine (the Crazyflie) is in a process of its own
   (processes.py), as many at once as `rtb dev test` would have workers with no stacks beside them
   (suite.py's `default_workers`: the CPUs and the free memory, or RTB_TEST_WORKERS). Such a run repeats exactly,
   whatever runs beside it.
3. `RealTime`: each run of a robot on the real-time host is in a stack of its own, several robots' at once, a match's
   two robots in one. The machine's keeper alone judges the machine's room: a run starts when it would take the run's
   trial now (room.py), and the stack then asks it as any does. The runs the machine can hold the
   fewest of at once go first (`_in_order`). It comes after `Lockstep`, never beside it: these runs go by the wall's
   clock, and the lockstep runs' load would move their times or void them.
4. `Ended`.

A pair is `Open` until its files are written, once every one of its runs has counted (`Recorded`), or until it fails
(`Failed`), and neither is ever left. A void run is made again by the world lane's rule (its `tried`): every run whose
every try was void is named, and none of them stops another. Any other failure of a run fails its pair alone: none of
its other runs begins a try, those under way end, and what they come to isn't used. Each pair's end is said as it
comes, by the thread that records, which alone changes any of this: the runs' threads only say how theirs ended
(phases.py).

**A signal** (Ctrl-C, SIGTERM) stops it, whole: as the images are made, it ends what makes them; after that nothing
more starts, each run under way is ended and its process or its stack removed, and then KeyboardInterrupt is raised.
A pair that isn't whole isn't written, and those already written stay. A second signal cuts none of it short.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..core.case_arg import CaseArg
from ..hosts.realtime import lane
from ..hosts.realtime.lane import Called
from ..hosts.teardown import owner
from ..moves import no_move, refused
from . import processes


@dataclass(frozen=True)
class Open:
    """Its runs are to be made or under way, and none of its files is written."""


@dataclass(frozen=True)
class Recorded:
    """Every run counted, and its files are written."""

    files: tuple[Path, ...]


@dataclass(frozen=True)
class Failed:
    """It isn't recorded, for `error`."""

    error: Exception


PairEnd = Recorded | Failed
PairPhase = Open | PairEnd
_PAIR_NEXT: dict[type, frozenset[type]] = {Open: frozenset({Recorded, Failed}), Recorded: frozenset(),
                                           Failed: frozenset()}


@dataclass(frozen=True)
class Preparing:
    """The images are made (the module's text)."""


@dataclass(frozen=True)
class Lockstep:
    """The runs in processes of their own, `workers` at once at the most."""

    workers: int


@dataclass(frozen=True)
class RealTime:
    """The runs in stacks of their own, as the machine's keeper has room."""


@dataclass(frozen=True)
class Ended:
    """No run is under way, and none will be."""


Phase = Preparing | Lockstep | RealTime | Ended
_NEXT: dict[type, frozenset[type]] = {Preparing: frozenset({Lockstep}), Lockstep: frozenset({RealTime, Ended}),
                                      RealTime: frozenset({Ended}), Ended: frozenset()}


@dataclass(frozen=True)
class Pair:
    """A pair to record: a run for each of `seeds`, `function(case, robot, seed)` in a process or a container of its
    own (a module's own function), and `write`, which writes its files from what the runs returned, in `seeds`'
    order, and says which. `match`: each run is a match of two of `robot`."""

    case: CaseArg
    robot: str
    seeds: tuple[int, ...]
    function: Callable[[str, str, int], dict]
    write: Callable[[list[dict]], list[Path]]
    match: bool = False

    def __post_init__(self) -> None:
        # a run for each seed, once: a seed named twice (a case's dev and test lists may share one) is one run, and a
        # pair with none has nothing to record. Its runs' ends are kept by seed, so until 30 November 2026 a pair with
        # a seed twice never had as many ends as seeds: it stayed open, and the recording said nothing of it
        seeds = tuple(dict.fromkeys(self.seeds))
        if not seeds:
            raise ValueError(f"{self.case} with {self.robot} has no seed to record")
        object.__setattr__(self, "seeds", seeds)


class _Recordee:
    """A pair as it is recorded: its phase, and what each of its runs that ended came to."""

    def __init__(self, pair: Pair):
        self.pair = pair
        self.stacked = bool(lane.unavailable(pair.robot))  # its runs are stacks, not processes
        self.phase: PairPhase = Open()
        self.ends: dict[int, Called] = {}
        self.failed = threading.Event()  # a run of it failed: none of the others begins a try (the lane's `tried`)

    def to(self, new: PairPhase) -> None:
        if type(new) not in _PAIR_NEXT[type(self.phase)]:
            raise no_move("Pair", self.phase, new)
        self.phase = new

    def call(self, seed: int) -> Called:
        pair = self.pair
        if self.stacked:
            return lane.call(pair.robot, pair.function, [pair.case.inside(), pair.robot, seed], match=pair.match)
        return processes.call(pair.function, [str(pair.case), pair.robot, seed])


@dataclass(frozen=True)
class _Run:
    of: _Recordee
    seed: int
    need: object  # room.py's `Need`


def record(pairs: Sequence[Pair], heard: Callable[[Pair, PairEnd], object] = lambda pair, end: None) -> list[PairEnd]:
    """Record `pairs` (the module's text): how each ended, in their order. `heard` is told of each as it ends."""
    return _Recording(pairs, heard).made()


class _Recording:
    def __init__(self, pairs: Sequence[Pair], heard: Callable[[Pair, PairEnd], object]):
        from .phases import Phases

        self._heard = heard
        self._pairs = [_Recordee(pair) for pair in pairs]
        self._runs = Phases(lambda **changes: None)  # the runs' threads, and the signals' word
        self.phase: Phase = Preparing()

    def _to(self, new: Phase) -> None:
        if type(new) not in _NEXT[type(self.phase)]:
            raise no_move("Recording", self.phase, new)
        if self._runs.under_way:
            raise RuntimeError(f"Recording: no move to {type(new).__name__} with {self._runs.under_way} runs under way")
        self.phase = new

    def made(self) -> list[PairEnd]:
        with owner():  # nothing runs yet: a signal is raised where it comes, and ends a build under way
            self._prepare()
        with owner(act=lambda: self._runs.stop(KeyboardInterrupt())):
            self._lockstep()
            if self._runs.why is None:
                self._real_time()
        self._to(Ended())
        if self._runs.why is not None:
            raise self._runs.why
        for one in self._pairs:  # none is left open in silence: a pair whose runs ended and that isn't recorded failed
            if isinstance(one.phase, Open):
                self._end(one, Failed(RuntimeError("its runs ended and it wasn't recorded (an error of RTB's own)")))
        return [one.phase for one in self._pairs]

    def _prepare(self) -> None:
        stacked = [one for one in self._pairs if one.stacked]
        for robot in dict.fromkeys(one.pair.robot for one in stacked):
            try:
                lane.image({robot})
            except Exception as e:  # noqa: BLE001 - whatever stopped it fails its own robot's pairs alone
                for one in stacked:
                    if one.pair.robot == robot:
                        self._end(one, Failed(e))

    def _lockstep(self) -> None:
        from .room import Need
        from .suite import default_workers

        runs = self._waiting(False, lambda one: Need())
        self._to(Lockstep(default_workers(stacks=False) if runs else 0))
        self._play(runs, self.phase.workers)

    def _real_time(self) -> None:
        from .room import Need

        runs = self._waiting(True, lambda one: Need(stack=lane.ask(one.pair.robot, match=one.pair.match)))
        self._to(RealTime())
        self._play(_in_order(runs), len(runs))  # the machine's room alone bounds them

    def _waiting(self, stacked: bool, need: Callable[[_Recordee], object]) -> list[_Run]:
        """Every run to make of the pairs that are in stacks, or of the others, with what each needs of the machine."""
        runs = []
        for one in self._pairs:
            if one.stacked == stacked and isinstance(one.phase, Open):
                try:
                    its = need(one)
                except Exception as e:  # noqa: BLE001 - its pair's alone
                    self._end(one, Failed(e))
                else:
                    runs += [_Run(one, seed, its) for seed in one.pair.seeds]
        return runs

    def _play(self, waiting: list[_Run], at_once: int) -> None:
        """Make every run of `waiting`, `at_once` together at the most, each as there is room for it (room.py's
        `starts`), until each has ended or a stop has ended them."""
        from . import room

        running: dict[str, object] = {}  # each run's need, by the word its stack asks with

        def more() -> bool:
            waiting[:] = [run for run in waiting if isinstance(run.of.phase, Open)]  # none of a pair that has failed
            try:
                i = room.starts([run.need for run in waiting], running, at_once, self._runs.aside)
                if i is None:
                    return False
                self._start(waiting.pop(i), running)
            except Exception as e:  # noqa: BLE001 - RTB's own: nothing may run on past it
                self._runs.stop(e)
                return False
            return True

        self._runs.play(more)

    def _start(self, run: _Run, running: dict[str, object]) -> None:
        from . import room

        if not isinstance(self.phase, RealTime if run.of.stacked else Lockstep):
            raise refused("Recording", "start", self.phase)
        word = uuid.uuid4().hex

        def work() -> Called | None:
            with room.asking_for(word):
                return lane.tried(lambda: run.of.call(run.seed), run.of.failed)

        def ended(came_to: Called | None, error: BaseException | None) -> None:
            del running[word]
            try:
                self._ended(run, came_to, error)
            except Exception as e:  # noqa: BLE001 - RTB's own, or `heard`'s: nothing may run on past it
                self._runs.stop(e)

        self._runs.start(work, ended)
        running[word] = run.need

    def _ended(self, run: _Run, came_to: Called | None, error: BaseException | None) -> None:
        """A run ended, heard by the recording's thread."""
        one = run.of
        if not isinstance(one.phase, Open):
            return  # another of its runs failed it
        if error is not None:
            if self._runs.why is not None:
                return  # the stop ended it, so it says nothing of its pair
            if not isinstance(error, Exception):
                return self._runs.stop(error)
            return self._end(one, Failed(error))
        if came_to is None:
            return  # it began no try once another had failed, which is heard too
        one.ends[run.seed] = came_to
        if len(one.ends) == len(one.pair.seeds):
            try:
                results = lane.all_counted([one.ends[seed] for seed in one.pair.seeds])
                end: PairEnd = Recorded(tuple(one.pair.write(results)))
            except Exception as e:  # noqa: BLE001 - its voids, or its files weren't written: its alone
                end = Failed(e)
            self._end(one, end)

    def _end(self, one: _Recordee, end: PairEnd) -> None:
        one.to(end)
        self._heard(one.pair, end)


def _in_order(runs: list[_Run]) -> list[_Run]:
    """Real-time runs, those this machine would hold the fewest of at once first (the keeper's own count, now), and
    otherwise as they were. Where one kind's trials are few whatever room there is, its runs take the longest: left
    to the end they would run on alone, with most of the machine idle."""
    from ..core.ending import MachineUnready
    from ..keeper import client as keeper

    if len({run.need for run in runs}) < 2:
        return runs
    try:
        at_once = {need: keeper.holds(need.stack)["count"] or 0 for need in {run.need for run in runs}}
    except MachineUnready:  # the machine doesn't say: each run's own start asks it again
        return runs
    return sorted(runs, key=lambda run: at_once[run.need])
