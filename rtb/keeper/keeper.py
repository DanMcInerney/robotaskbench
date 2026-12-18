"""The keeper's state and its moves: which trials have room on the
machine, in what order the ones that wait get it, which boot now, and what each one's end teaches.

It is the one owner of the machine's state, held in memory and changed under one lock:

- **Room, in the order asked.** `admit` waits until the trial fits (room.py) beside the trials that have room and
  beside every trial that asked before it and still waits, so a large trial is not starved by small ones that come
  later. It says why it waits, once for each reason.
- **Boots off the worlds' cores.** A trial boots on the rest of the machine, where its own solver's box and its
  robot will run: its world is put on the worlds' cores only once it is up (`booting`, which whoever places
  containers asks). A world's start is a burst of two CPUs and more (its model built, its camera's read), and on
  the cores the running worlds share it made them late: nine trials started together on a DGX Spark had 4 worlds
  83 to 362 ms late in their first minute (1 December 2026). A trial with room waits for its boot's turn (`boot`):
  the boots under way and its own, each at its kind's measured burst, fit what the trials that are up leave of
  the rest's CPUs. One boot always may.
- **What an end teaches.** `ended` gives the target its verdict (target.py) and the kind what the trial used
  (kinds.py): of its CPUs, what it used in all but its busiest seconds (`AT_ITS_BUSIEST`), from what `measured`
  has kept of each second; of its memory, the most.
- **Gone.** `gone` lets the trial's room go, once its things are removed.

A trial here is `Waiting`, then `Admitted` (it holds room; nothing of it runs), `Booting`, `Up`, `Ended` (its verdict
is in; its things may still be there) and gone, which is no state: it is not in the table any more. Each move is
`_to`'s, against `NEXT`.

Nothing here asks Docker or reads the machine: what the machine is now is told to it (`look`), each second, by
whoever measures (measuring.py). So a test drives it with a machine of its own making.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from ..moves import no_move
from . import placing, room, target as targets
from .kinds import Kinds
from .room import Ask, Held, Machine, Use

# What a trial is counted to use of its CPUs: more than it used in this share of its seconds. Its one busiest second
# is not what the room must hold: a world's second of 2.3 CPUs among 170 of 0.45 (a picture's context made again, a
# page of its record written) is what the worlds' headroom is for (placing.py's HEADROOM), and counted as the kind's
# use it left a DGX Spark room for four trials where nine had run (1 December 2026).
AT_ITS_BUSIEST = 0.95
# Live CPU feedback while a trial is up: once enough 1-Hz samples arrive, sustained active load above historical
# calibration expands world core placement and curbs over-admission before trials finish.
LIVE_CPU_SAMPLES = 10  # median over 10..19 samples ignores short startup blips
LIVE_CPU_P95_SAMPLES = 20  # p95 (`_at_its_busiest`) once >= 20 samples exist, matching `ended()`
# How often a trial that waits for room looks whether its owner has gone: one that gave up holds the ones behind it
# until the keeper sees it
GONE_LOOK_S = 0.2
FRAME_FRESH_S = 2.0  # renderer reports once a second and may disappear without a last report
BOOT_CPU_FLOOR = 1.0  # minimum boot-burst CPU reserve (fast boots can finish between 1 Hz cgroup samples)


@dataclass(frozen=True)
class Waiting:
    since: float


@dataclass(frozen=True)
class Admitted:
    since: float


@dataclass(frozen=True)
class Booting:
    since: float


@dataclass(frozen=True)
class Up:
    since: float


@dataclass(frozen=True)
class Ended:
    since: float
    what: targets.What


State = Waiting | Admitted | Booting | Up | Ended
NEXT: dict[type, frozenset[type]] = {
    Waiting: frozenset({Admitted}),
    Admitted: frozenset({Booting, Ended}),
    Booting: frozenset({Booting, Up, Ended}),  # a boot that failed is tried once more, as a boot
    Up: frozenset({Booting, Ended}),  # a boot that failed after its robots were up is tried once more too
    Ended: frozenset(),
}


@dataclass
class Trial:
    """One trial on the machine: what was asked for it, where it is, and the most it has been measured to use."""

    ident: str
    ask: Ask
    state: State
    taken_gb: float = 0.0
    used: Use = Use(0.0, 0.0, 0.0)  # the most seen of it so far, each figure by itself
    boot: Use = Use(0.0, 0.0, 0.0)  # and while it booted
    owner: str | None = None  # whose it is, in its owner's own word (a run's name for it): told back in `status`
    parallel: int = 1  # peak number of camera trials sharing this device
    slot: str | None = None  # persistent cgroups, assigned only for this trial
    seconds: list = field(default_factory=list)  # (world_cpus, robot_cpus, box_cpus) in each second it was up
    live_cpus: tuple[float, float, float] | None = None  # sustained live CPU estimate once LIVE_CPU_SAMPLES arrive


class NoSuchTrial(KeyError):
    """A trial the keeper does not hold: never admitted here, or gone."""


class Keeper:
    """The machine's state (the module's text). `clock` is its time (monotonic seconds)."""

    def __init__(self, kinds: Kinds, clock: Callable[[], float] = time.monotonic):
        self.kinds, self.clock = kinds, clock
        self.changed = threading.Condition()
        self.trials: dict[str, Trial] = {}  # in the order asked
        self.machine: Machine | None = None  # as last looked at
        self._frames: dict[str, deque[tuple[float, float]]] = {}  # device -> (report time, frame share)
        self.target: targets.Target = targets.Profiling()

    # ------------------------------------------------------------------------------------------- the machine, told
    def look(self, machine: Machine) -> None:
        """The machine as just measured, its target the keeper's own."""
        with self.changed:
            self.machine = replace(machine, target=self.target.share)
            self.changed.notify_all()

    def frames(self, device: str, share: float) -> None:
        """Live frame latency can only defer a join. Never learn it as a permanent drawing cost."""
        if not 0 < share < math.inf:
            return
        with self.changed:
            if any(t.ask.device == device and isinstance(t.state, Up) for t in self.trials.values()):
                self._frames.setdefault(device, deque(maxlen=2)).append((self.clock(), share))
                self.changed.notify_all()

    def _frame_share(self, trial: Trial) -> float:
        device = trial.ask.device
        if not isinstance(trial.state, Up) or not device or device not in self._frames:
            return 0.
        reports = self._frames[device]
        latest = reports[-1][0]
        if self.clock() - latest >= FRAME_FRESH_S:
            return 0.
        # A single dip between busy seconds cannot establish recovery. Forget the previous
        # report across a gap or a new trial, even when the same device is reused.
        return max((share for when, share in reports
                    if trial.state.since <= when and latest - when < FRAME_FRESH_S), default=0.)

    def measured(self, ident: str, *, world_cpus: float, robot_cpus: float, memory_gb: float, taken_gb: float,
                 box_cpus: float = 0.0, box_memory_gb: float = 0.0) -> None:
        """What a trial's containers used over the last second, and what they hold of their memory now."""
        with self.changed:
            trial = self.trials.get(ident)
            if trial is None:
                return
            trial.taken_gb = taken_gb
            seen = Use(world_cpus, robot_cpus, memory_gb, box_cpus=box_cpus, box_memory_gb=box_memory_gb)
            which = "boot" if isinstance(trial.state, (Admitted, Booting)) else "used"
            if isinstance(trial.state, Up):
                trial.seconds.append((world_cpus, robot_cpus, box_cpus))
                n = len(trial.seconds)
                if n >= LIVE_CPU_SAMPLES:
                    pick = _at_its_busiest if n >= LIVE_CPU_P95_SAMPLES else _median
                    trial.live_cpus = (
                        pick([second[0] for second in trial.seconds]),
                        pick([second[1] for second in trial.seconds]),
                        pick([second[2] for second in trial.seconds]),
                    )
            was = getattr(trial, which)
            setattr(trial, which, Use(max(was.world_cpus, seen.world_cpus), max(was.robot_cpus, seen.robot_cpus),
                                      max(was.memory_gb, seen.memory_gb),
                                      box_cpus=max(was.box_cpus, seen.box_cpus),
                                      box_memory_gb=max(was.box_memory_gb, seen.box_memory_gb)))

    # ------------------------------------------------------------------------------------------- a trial's moves
    def _to(self, trial: Trial, new: State) -> None:
        if type(new) not in NEXT[type(trial.state)]:
            raise no_move(f"the trial {trial.ident}", trial.state, new)
        trial.state = new
        self.changed.notify_all()

    def held(self, before: Trial | None = None) -> list[Held]:
        """The trials that have room; with `before`, those and every trial that asked before it and still waits,
        counted as if it had room too. Reprice for new arrivals without changing
        the original admission evidence needed to lift a camera limit."""
        with self.changed:
            return [self._priced(trial) for trial in self.trials.values() if trial is not before and (
                not isinstance(trial.state, Waiting) or (before is not None and self._asked_before(trial, before)))]

    def asked(self) -> list[Held]:
        """Every trial the keeper holds, those that still wait for room among them: what one more would stand
        behind."""
        with self.changed:
            return [self._priced(trial) for trial in self.trials.values()]

    def _live_ask(self, trial: Trial, priced: Ask | None = None) -> Ask:
        """Effective ask for a held trial: historical estimate raised by sustained live CPU load while up."""
        ask = self.kinds.priced(trial.ask) if priced is None else priced
        if trial.live_cpus is None or not isinstance(trial.state, (Up, Ended)):
            return ask
        live_world, live_robot, live_box = trial.live_cpus
        use = ask.use
        world = max(use.world_cpus, live_world)
        robot = max(use.robot_cpus, live_robot)
        box = max(use.box_cpus, live_box) if (use.box_cpus > 0.0 and ask.boxes) else use.box_cpus
        if world == use.world_cpus and robot == use.robot_cpus and box == use.box_cpus:
            return ask
        return replace(ask, use=replace(use, world_cpus=world, robot_cpus=robot, box_cpus=box))

    def _priced(self, trial: Trial) -> Held:
        return Held(self._live_ask(trial), trial.taken_gb, isinstance(trial.state, Waiting),
                    self._frame_share(trial))

    def _asked_before(self, trial: Trial, other: Trial) -> bool:
        order = list(self.trials)
        return order.index(trial.ident) < order.index(other.ident)

    def admit(self, ident: str, ask: Ask, say: Callable[[str], None] = lambda why: None,
              stop: Callable[[], bool] = lambda: False, owner: str | None = None) -> bool:
        """Room for the trial `ident`, once it fits (the module's text): True, or False where `stop` said to give up
        (its owner went, or stopped it). `say` hears each new reason it waits for."""
        with self.changed:
            trial = self.trials[ident] = Trial(ident, ask, Waiting(self.clock()), owner=owner)
            said = None
            while True:
                if stop():
                    del self.trials[ident]
                    self.changed.notify_all()
                    return False
                trial.ask = self.kinds.priced(ask)  # a preceding trial may have finished while waiting
                why = "the keeper has not looked at the machine yet" if self.machine is None else (
                    room.fits(trial.ask, self.held(before=trial), self.machine))
                if why is None:
                    self._to(trial, Admitted(self.clock()))
                    return True
                if why != said:
                    said = why
                    say(why)
                self.changed.wait(GONE_LOOK_S)

    def resume(self, ident: str, ask: Ask, owner: str | None = None, booting: bool = False,
               slot: str | None = None) -> None:
        """A trial that runs already, whose owner has taken its line up again: with a keeper that did not admit it
        (the one that did has died), it has its room, as it had, booting where its owner says it is, else up; with
        this one, it is as it was."""
        with self.changed:
            # A newly adopted owner cannot prove which camera limit admitted it before the restart.
            if ident not in self.trials:
                self.trials[ident] = Trial(ident, replace(ask, camera_limit=None), Booting(self.clock()),
                                           owner=owner, slot=slot)
                if not booting:
                    self.up(ident, slot)
            self.changed.notify_all()

    def boot(self, ident: str, stop: Callable[[], bool] = lambda: False) -> bool:
        """The trial's turn to boot (the module's text): True, or False where `stop` said to give up."""
        with self.changed:
            trial = self._trial(ident)
            while True:
                if stop():
                    return False
                booting = [t for t in self.trials.values() if isinstance(t.state, Booting) and t is not trial]
                priced = self.kinds.priced(trial.ask) if trial.ask.device else trial.ask
                cam_booting = [t for t in booting if t.ask.device == trial.ask.device] if trial.ask.device else []
                # Classic OpenGL and unmeasured cameras boot one at a time on a device; calibrated non-GL
                # (sharded Filament) cameras boot concurrently as far as `_bursts_fit`, `frame_wait`
                # (including in-flight boots), and `FRAME_FRESH_S` allow.
                parallel_ok = (bool(trial.ask.device) and not trial.ask.gl_scene and priced.draw_measured
                               and all(not t.ask.gl_scene and self.kinds.priced(t.ask).draw_measured
                                       for t in cam_booting))
                busy = bool(trial.ask.device and trial.ask.use.draw_s and cam_booting and not parallel_ok)
                # Admission is a forecast. Recheck live pins after cancellations and restarts.
                if trial.ask.device:
                    up = [t for t in self.trials.values() if isinstance(t.state, Up)
                          and t is not trial and t.ask.device == trial.ask.device]
                    live = [self._priced(t) for t in up]
                    pending_draw = sum(room.frame_need(self.kinds.priced(t.ask)) for t in cam_booting)
                    busy = busy or room.scene_wait(trial.ask, live) is not None
                    busy = busy or room.frame_wait(priced, live, pending_draw=pending_draw) is not None
                    # Back-to-back reservations can predate the last boot. Give a reporting renderer
                    # one window to observe that new stream before starting yet another.
                    if len(up) > 1 and any(h.frame_share for h in live):
                        busy = busy or any(self.clock() - t.state.since < FRAME_FRESH_S for t in up)
                    # If a Place trial wins this race it can strand the first admitted GL upload.
                    if not trial.ask.gl_scene and not live:
                        busy = busy or any(isinstance(t.state, Admitted) and t.ask.gl_scene
                                           and t.ask.device == trial.ask.device for t in self.trials.values())
                if not busy and (not booting or self._bursts_fit([*booting, trial])):
                    self._to(trial, Booting(self.clock()))
                    return True
                self.changed.wait(1.0)

    def _bursts_fit(self, booting: list[Trial]) -> bool:
        """Whether these trials' boots fit the rest of the machine together (the module's text): what its CPUs
        have beyond what the trials that are up are promised there (their solvers' boxes) and use (their robots)."""
        sets = self.layout()
        if sets is None:
            return False
        up = [self._live_ask(t) for t in self.trials.values() if isinstance(t.state, (Up, Ended))]
        spare = len(sets.rest) - room.rest_cpus(up)
        return sum(max(BOOT_CPU_FLOOR, t.ask.use.boot_cpus) for t in booting) <= spare + 1e-9

    def booting(self, ident: str) -> bool:
        """Whether the trial `ident` has room and is not up yet: its world runs on the rest of the machine until
        it is (the module's text). A trial the keeper does not hold is not booting."""
        with self.changed:
            trial = self.trials.get(ident)
            return trial is not None and isinstance(trial.state, (Admitted, Booting))

    def up(self, ident: str, slot: str | None = None) -> None:
        """The trial's boot is over: its robots are up. Said of a trial that is up, nothing moves: its owner took its
        line up again before the answer came (wire.py)."""
        with self.changed:
            trial = self._trial(ident)
            if not isinstance(trial.state, Up):
                self._to(trial, Up(self.clock()))
                trial.slot = slot
                if trial.ask.device:
                    sharing = [t for t in self.trials.values() if isinstance(t.state, Up)
                               and t.ask.device == trial.ask.device]
                    for t in sharing:
                        t.parallel = max(t.parallel, len(sharing))

    def ended(self, ident: str, what: targets.What, draw_s: float | None = None) -> str | None:
        """Count a completion once. CPU and memory need a counted trial with world samples.
        The camera can still report its drawing time and missed deadlines on an invalid trial."""
        with self.changed:
            trial = self._trial(ident)
            if isinstance(trial.state, Ended) and trial.state.what is what:
                return None
            was_up = isinstance(trial.state, Up)
            self._to(trial, Ended(self.clock(), what))
            if not was_up or self.kinds.recorded(trial.ask, ident):
                return None
            self.target = targets.moved(self.target, what, self.clock())
            used = None
            if what is targets.What.COUNTED and trial.seconds and trial.used.memory_gb and trial.used.world_cpus:
                world, robot, box = (_at_its_busiest([second[i] for second in trial.seconds]) for i in (0, 1, 2))
                used = Use(
                    world_cpus=world, robot_cpus=robot, memory_gb=trial.used.memory_gb,
                    boot_cpus=trial.boot.world_cpus + trial.boot.robot_cpus,
                    box_cpus=box, box_memory_gb=trial.used.box_memory_gb)
            return self.kinds.add(trial.ask.kind, used, device=trial.ask.device, draw_s=draw_s,
                                  what=what, parallel=trial.parallel, trial=ident,
                                  admitted_limit=trial.ask.camera_limit, solver=trial.ask.solver,
                                  boxes=len(trial.ask.boxes))

    def gone(self, ident: str) -> None:
        """The trial's things are removed: its room is free."""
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
        """Where the trials that have room run now (placing.py); None before the first look at the machine."""
        with self.changed:
            if self.machine is None:
                return None
            return room.laid([self._live_ask(t) for t in self.trials.values()
                              if not isinstance(t.state, Waiting)], self.machine)

    def laid(self, stop: Callable[[], bool] = lambda: False) -> placing.Layout | None:
        """`layout`, once there is one: a keeper just started takes its trials' lines up again before its first look
        at the machine (rtb/keeper/__main__.py), and tells them where they run after it. None where `stop` said to
        give up first."""
        with self.changed:
            while self.machine is None:
                if stop():
                    return None
                self.changed.wait(GONE_LOOK_S)
            return self.layout()

    def status(self) -> dict:
        with self.changed:
            sets = self.layout()
            return {"target": {"state": type(self.target).__name__, "share": self.target.share},
                    "frame_share": {t.ask.device: share for t in self.trials.values()
                                    if (share := self._frame_share(t))},
                    "trials": [{"id": t.ident, "kind": t.ask.kind, "state": type(t.state).__name__, "owner": t.owner}
                               for t in self.trials.values()],
                    "kinds": {kind: use.trials for kind in self.kinds.seen if (use := self.kinds.use(kind))},
                    "layout": None if sets is None else {"worlds": list(sets.worlds), "rest": list(sets.rest),
                                                         "interrupts": list(sets.interrupts)}}


def _median(seconds: list[float]) -> float:
    """Lower median of `seconds`: immune to short bursts before enough samples exist for p95."""
    ordered = sorted(seconds)
    return ordered[(len(ordered) - 1) // 2]


def _at_its_busiest(seconds: list[float]) -> float:
    """What a trial used of its CPUs in all but its busiest seconds (`AT_ITS_BUSIEST`); 0 for one never seen up."""
    if not seconds:
        return 0.0
    ordered = sorted(seconds)
    return ordered[max(0, math.ceil(AT_ITS_BUSIEST * len(ordered)) - 1)]
