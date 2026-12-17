"""The base of a real-time kit: its adapter, `RealtimeKit`, and its wire, `RealtimeWire`.

A kit's adapter subclasses `RealtimeKit` for its body (`build`), its device side (`DEVICES`, `layout`) and the check that its
robot is up (`booted`). Its wire module subclasses `RealtimeWire` as its `Wire` and declares it, with `REALTIME`, in
its `KIT_LINK`. The base does five things and no more:
- **The clock** (`Moment`): a physics step's number and its moment on the host's clock, whole numbers both. MuJoCo keeps
  its time as a float sum of steps, which drifts off every grid of nanoseconds, so this base alone turns it into a step
  (`step_at`), and a kit's own work at each step (`sense_body`, `step_body`) is given a `Moment` and no float. A match's
  two kits are on one physics clock, so a step has one number for both.
- **Boot**, in `start`: it meets the robot's launcher, powers on, and steps the physics on the wall clock until `booted` says
  the robot is up, before the world's ready line, each step as an episode's (`control`, then the step), so a kit's own
  work at each step runs through the boot too. A robot that doesn't boot in `boot_limit_s`, one of whose units exits as
  it shouldn't (`_check_boot`, every kit's, before each `booted`), or whose `booted` raises `BootFailed`, ends the world
  by name before any solver has seen it and tells so in the stack's out (rtb/core/ending.py), where the seal and the
  world lane read it and try once more with new containers (boots.py's `boot_tries`). Outside a stack no kit meets a
  robot (`unavailable`). The boot's end is marked in the stack's out (`BOOTED`), which lets the next stack on the
  machine boot (its stack tells the machine's keeper it is up: rtb/trial/stack.py). Under the seal (`HOLD` in the world's environment) the robot then runs on as in the boot while the seal sets up the agent's side, until
  it marks `AGENT_SET` (`_hold`), so none of the seal's setup is on the solver's clock. The physics' clock
  then starts again at 0, since the episode's 0 is the ready line: a kit's schedules keyed on it start again with it.
  From the boot's end (under the seal, the seal's mark) to the episode's first step, while the episode is made and the
  agent resets, the gap's window is open (world.py's `open_gap`; the final review's F27): the devices process serves the
  robot's devices through it as through any time, and the window says which answers are the report's `gap`. In a
  match (two robots on the real-time host against one world) both boot at once, under one mark of the boot's end, and
  under the seal both are held, the world stepping both, until the seal's one mark for both agents: `JointBoot`.
- **Advance**, in `control`, before each physics step: `HostClient.advance`, so the step waits for its moment on the wall.
  The first step after the boot sets that moment, so the world's clock and the episode's meet there. In a match the
  world's one pacer advances both robots' hosts to one moment before either kit's control (`JointBoot.control`).
- **Cut**, in `RealtimeWire.cut`: the time goes in the trial's folder as `cut` (a match side's `cut-<side>`:
  `cut_of`), and the host's cutter of that robot's agent, which waits for it, takes the agent's interface on the
  robot's network down (`rtb/trial/trial.py`). The robot runs on through the hold window,
  its own network up, logins and what they started included, with no way to the agent.
- **Save**: the host's report, `realtime.json`, and the units' logs, in the robot's `robot/` (rtb/record); and in
  the result, the gate's verdict on whether the run counts (`gate.py`), with the host's samples: a Windows host's of
  its wait for the VM's CPUs, placed by its clock against the VM's, and the robot's cgroup's.

**The devices process**. A kit sets `DEVICES`
(its `<robot>_devices` module, or a file's path for a test's) and gives the tables its plant and its devices share (`layout`,
made in `bind`: a memfd, or on a host with none a buffer of the plant's own, for a body held with no robot behind it) and the
process its models; and `start` makes a `HostClient` (client.py). The robot's device calls are answered by a process of its own,
from the tables, whatever a step is doing: a step late makes the tables' values old (the world's lag) and never an answer late.
A robot with `Mailbox` nodes gives the plant's side of them as `mailboxes`: the client publishes its replies and takes its
frames at each step. A process that fails before the ready line fails the boot (`_alive`); after it the gate voids the run
(`devices_failed`).

`on_wall_clock` tells the bridge (rtb/core/bridge.py) that this world doesn't wait for a first request and never waits for
its client between ticks: the device calls are served while it would.

**The `stall` fault** is a test's, for `rtb dev staleness` and the busy-physics tests: a `Stall` set as
the kit's `stall` attribute holds the physics' thread, busy, for `ms` at each of its moments of the episode, as a host that stalls
does, and the next step's lag in the report is the hold. It is an attribute and no option, flag or environment variable, so no
case, run or sealed world reaches it: `start` refuses it under the seal (`HOLD` in the environment) and on a run without RTB's
relay, which is not a reference's run, before any host is made. A stalled run's report says so (`stall`), beside the gate's verdict
(`judged`); the gate's `worst.stall_ms` is another thing, the world's cgroup's wait for a CPU.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ...core.ending import tell
from ...core.voids import camera_voids
from ...kits.base import KitAdapter
from ...kits.picture_ring import Crossing
from ...kits.wire import Wire
from ...moves import no_move, refused
from ...mujoco import diverged
from . import (
    AGENT_SET,
    BOOTED,
    HOLD,
    HOST_CLOCK,
    HOST_WAIT,
    JUDGED,
    PICTURES,
    ROBOT_CPU,
    ROOT,
    WORLD_OUT,
    BootFailed,
    Realtime,
    cut_of,
    evidence,
    in_a_stack,
    measured,
    out_of,
    volume_of,
)
from .relay import Relay
from .tables import PLANT, Tables

if TYPE_CHECKING:
    from .client import HostClient

# the seal's setup after the boot (`_hold`): how often the world looks for its mark, in the physics' seconds, and how long
# it waits at the most (the agent's container and the login's key, under a builder's load: the seal's REALTIME_READY_S)
HOLD_LOOK_S, HOLD_LIMIT_S = 0.05, 300.0
HOST_WAIT_LATE_S = 3.0  # how long the gate waits for the host's samples of the last second: one comes each second


@dataclass
class Stall:
    """The test-only fault (the module's text): the physics' thread held `ms` at each of `at_s`, the episode's seconds,
    ascending, one hold a step at the most. `made` is each hold as `(t, held_ms)`, `t` the step it came at. The kit holds it
    from the episode's first step, never in the boot or the seal's hold."""

    ms: float
    at_s: tuple[float, ...]
    made: list[tuple[float, float]] = field(default_factory=list)

    def hold(self, t: float) -> None:
        if len(self.made) == len(self.at_s) or t < self.at_s[len(self.made)]:
            return
        began = time.perf_counter_ns()
        end = began + round(self.ms * 1e6)
        while time.perf_counter_ns() < end:  # busy: the thread keeps running, as a stalled host's does
            pass
        self.made.append((t, (time.perf_counter_ns() - began) / 1e6))


def stall_moments(per_min: float, seed: int, until_s: float) -> tuple[float, ...]:
    """One moment in each window of `60 / per_min` s from the episode's 0 to `until_s`, uniform in its window and drawn by the
    seed and the window's number alone, so one seed gives the same moments to every robot and run."""
    window = 60.0 / per_min
    count = int(np.ceil(until_s / window))
    return tuple(float((n + np.random.default_rng([seed, n]).random()) * window) for n in range(count))


@dataclass(frozen=True, slots=True)
class Moment:
    """A physics step's start: `step`, its number on the physics' clock (0 at power-on, in a match the later one, and 0
    again at the episode's first step), and `t_ns`, its moment on the host's clock: the phase's anchor and `step` whole
    steps. What a kit does on a grid, it does on one of these."""

    step: int
    t_ns: int


def step_at(t: float, step_ns: int) -> int:
    """The number of the physics step that starts at `t` on MuJoCo's clock: the one place that float becomes a step. The
    clock adds a step's length at each step, and that sum's rounding with it. Rounded to the nanosecond it is off from
    167.293 s on with 0.5 ms steps, from 257.208 s with 2 ms ones and from 629.575 s with 5 ms ones, and after an hour
    it is 504, 71 and 55 ns off (summed on 30 November 2026): no grid of whole nanoseconds, where the nearest step is
    plain. A time a quarter of a step or more off its step is no step's start, and is refused."""
    step = round(t * 1e9 / step_ns)
    if abs(t * 1e9 - step * step_ns) * 4 >= step_ns:
        raise ValueError(f"no physics step of {step_ns} ns starts at {t!r} s")
    return step


@dataclass(frozen=True, slots=True)
class Bound:
    """Bound to its body, its robot not yet powered on."""


@dataclass(frozen=True, slots=True)
class Met:
    """Its `host` (client.py's `HostClient`) made and meeting the robot's launcher, then met, until power-on; a meet or a
    power-on that failed leaves it here, for `close`."""

    host: HostClient


@dataclass(frozen=True, slots=True)
class Booting:
    """From power-on to `booted`: the physics' clock is the host's from `anchor_ns` (a lone robot's 0, a match's the later
    power-on on this host's clock)."""

    host: HostClient
    anchor_ns: int


@dataclass(frozen=True, slots=True)
class Holding:
    """Booted, under the seal, until its mark: the boot's clock runs on."""

    host: HostClient
    anchor_ns: int


@dataclass(frozen=True, slots=True)
class Gap:
    """The gap's window, from the boot's end (under the seal, its mark) to the episode's first step: no clock."""

    host: HostClient


@dataclass(frozen=True, slots=True)
class Episode:
    """From the episode's first step: `anchor_ns` is the episode's 0 on the host's clock."""

    host: HostClient
    anchor_ns: int


@dataclass(frozen=True, slots=True)
class Closed:
    """Its host closed."""


Phase = Bound | Met | Booting | Holding | Gap | Episode | Closed
BOUND, CLOSED = Bound(), Closed()
_NEXT: dict[type, frozenset[type]] = {
    Bound: frozenset({Met, Closed}),
    Met: frozenset({Booting, Closed}),
    Booting: frozenset({Holding, Gap, Closed}),
    Holding: frozenset({Gap, Closed}),
    Gap: frozenset({Episode, Closed}),
    Episode: frozenset({Closed}),
    Closed: frozenset({Closed}),
}


@contextmanager
def _failed_boot_told() -> Iterator[None]:
    """The boot's edge: a `BootFailed` that leaves it is told in the stack's out (rtb/core/ending.py), whatever runs the
    world, so the world lane's host reads of pytest's and a call's worlds what the seal's reads of `python -m rtb.trial`'s. A match's
    is told by its joint boot, where the failure is, and not by the other robot's start that fails with it (`arrive`)."""
    try:
        yield
    except BootFailed as failed:
        if os.path.isdir(WORLD_OUT):
            tell(Path(WORLD_OUT), failed.ending())
        raise


class RealtimeKit(KitAdapter):
    """A kit whose maker's programs run on the real-time host. A subclass sets `REALTIME` (its wire module's) and `DEVICES`, gives
    `layout` and `devices_config`, and gives `booted`. What its body does at each physics step, the boot's and the
    episode's, is its `sense_body` and `step_body`: it overrides those and not `control`, and its time is the `Moment`
    it is given (or `moment_at`'s), never the physics' float.

    Its `phase` (the module's text) is `Bound` until its devices process is made, then `Met` until power-on, then
    `Booting`, then under the seal `Holding` until the seal's mark, then `Gap` (the gap's window open), then `Episode` from
    the episode's first step; `close` makes it `Closed` from any of them. Each from `Met` to `Episode` carries the host,
    which `host` reads (None in `Bound` and `Closed`). The physics' clock is on the host's from an anchor that only
    `Booting`, `Holding` and `Episode` have: the boot's through the boot and the hold, the episode's 0 in the episode. A
    boot that fails leaves it `Met`, `Booting` or `Holding`, which no reader takes for an episode. `start` but when
    `Bound` (before anything of it is made; a kit's own `start` prepares its body first), `advance` outside the boot, the
    hold, the gap and the episode, and `judged` outside the episode, are refused."""

    REALTIME: Realtime
    # an unsealed run, RTB's own hosting: the kit's `reference_units` too, RTB's relay to the robot (the design's §2), which
    # only `kits.wire.relayed` sets
    KIT_OPTIONS = frozenset({"relay"})
    boot_limit_s = 120.0  # wall seconds from power-on to `booted`, under load
    on_wall_clock = True
    # The kit's device side (the module's text): its module, `<robot>_devices`, whose `make(layout, tables, config)` gives the
    # devices process its models, and the tables the two sides share (`layout`); `devices_config` is what `make` is given, as JSON
    DEVICES: str
    tables = None  # the plant's side of them, rtb/hosts/realtime/tables.py's `Tables`
    stall: Stall | None = None  # the test-only fault (the module's text): set by code that holds the kit, never by an option
    joint: JointBoot | None = None  # a match's robots' one boot and one pacer, which the plant sets; None for a lone robot
    # RTB's relay on the robot (relay.py), on an unsealed run: its socket in the volume, the kit's (`RELAY_SOCKET`), made
    # in `bind` for its side, flushed each step, closed with the kit; reported when it lost a line, and with
    # `RELAY_REPORTS_SENT` whenever it was used (the Microduck's records have always had it so)
    RELAY_SOCKET: str | None = None
    RELAY_REPORTS_SENT = False
    relay: Relay | None = None
    volume, out = ROOT, WORLD_OUT  # a lone robot's, until `bind` reads its entity (a match's side has its own)
    # A camera whose pictures cross to the robot's own computer (rtb/kits/picture_ring.py): the kit gives its pictures
    # (`ring_pictures`: its parts and its converter), and this base owns the rest, once for every such kit: where they
    # cross, the instant each shows, and the delay its sheet states, which its robot's unit keeps (`Crossing`); they are made
    # when a camera is asked for (`camera_config`), as the camera's `tap`, or with `PICTURES_RAW` its `raw`; the first is in
    # the ring before power-on, or the run ends by name (`start`); the plant asks for a picture when one is due, at each
    # step of the episode and none in the boot (rtb/mujoco/eye.py); the report counts those that didn't reach the ring,
    # which voids the run (`own_report`'s `pictures`: rtb/core/voids.py); and `close` closes the ring. The ring is in
    # the camera's volume (`PICTURES`), which the robot's container cannot write.
    pictures = None
    PICTURES_DEPTH = False  # an optional aligned PNG in the same ring slot as RGB
    PICTURES_RAW = False
    PICTURES_FIXED_SIZE = False  # the converter requires the renderer to match the first ring part
    phase: Phase = BOUND
    steps = 0  # the physics steps taken from power-on: the boot's, the seal's hold's and the episode's

    def layout(self):
        """The tables' layout (tables.py's `Layout`)."""
        raise NotImplementedError

    def devices_config(self, seed: int) -> dict:
        """What the kit's device side is made with: JSON."""
        return {}

    def mailboxes(self):
        """The plant's side of the robot's `Mailbox` nodes (mailbox.py's `Boxes`), or None for a robot with none."""
        return None

    @staticmethod
    def unavailable() -> str | None:
        """Outside a stack, why not: the robot's programs run in a container beside the world's, which shares the
        robot's volume. The world lane and the seal run it in one, on any host."""
        if in_a_stack():
            return None
        return ("its programs run in a robot's container beside the world's: the world lane and the seal run it in a "
                "stack (rtb/trial/stack.py)")

    def booted(self, host) -> bool:
        """True once the robot is up; False while it's booting; `BootFailed(why)` when it won't, for a reason of the
        robot's own: what fails any robot's boot is checked before this is asked (`_check_boot`)."""
        raise NotImplementedError

    def ring_pictures(self, crossing: Crossing):
        """The kit's camera's pictures for its robot's computer (rtb/kits/picture_ring.py's `Pictures`, made with
        `crossing`: where they cross, the instant each shows, and its sheet's delay), or None for a kit with no such
        camera."""
        return None

    def camera_config(self, option):
        """The kit's camera, and with it the robot's own copy of each picture (the class's text)."""
        cfg = super().camera_config(option)
        if cfg is None:
            return None
        if self.pictures is None:
            self.pictures = self.ring_pictures(Crossing(self.in_volume(PICTURES), self.shown_ns, self.camera_latency_s,
                                                        float(cfg["hz"])))
            if self.pictures is not None and self.PICTURES_DEPTH and cfg.get("depth"):
                self.pictures.require_depth()
        if self.pictures is None:
            return cfg
        if self.PICTURES_FIXED_SIZE:
            # A shared case can carry image dimensions from a different robot.
            primary = self.pictures.parts[0]
            cfg.update(width=primary.width, height=primary.height)
        return {**cfg, **({"encoding": "rgb", "raw": self.pictures} if self.PICTURES_RAW else {"tap": self.pictures})}

    def shown_ns(self, t: float) -> int | None:
        """The instant a picture of the episode's time `t` shows, on CLOCK_MONOTONIC: the step's moment on the host's
        clock, as `advance` waits for it. None out of the episode, where the world's time has no moment on the wall (the
        first picture, drawn before power-on). Called on the renderer's thread: a phase is read whole or not at all."""
        phase = self.phase
        return phase.host.t0 + self._moment(phase, t).t_ns if type(phase) is Episode else None

    def sense_body(self) -> None:
        """The kit's own, before the step's wait: what its devices answer from meanwhile, read off the body as it is.
        Default nothing."""

    def step_body(self, moment: Moment) -> None:
        """The kit's own, after the step's wait: its body for the step that starts at `moment`. Default nothing."""

    def moment_at(self, t: float) -> Moment:
        """The physics step that starts at `t`, in the phases with a clock: from power-on to the boot's end, in the
        seal's hold, and in the episode. Refused by name in any other."""
        phase = self.phase
        if not isinstance(phase, (Booting, Holding, Episode)):
            raise refused(type(self).__name__, "moment_at", phase)
        return self._moment(phase, t)

    def _moment(self, phase: Booting | Holding | Episode, t: float) -> Moment:
        step = step_at(t, self.step_ns)
        return Moment(step, phase.anchor_ns + step * self.step_ns)

    def _check_pictures(self) -> None:
        """Before power-on: when the plant renders, the camera's first picture is in the ring, or the run ends by name."""
        if self.pictures is None or self.camera_feed is None:  # no camera, or a plant that draws none: no ring
            return
        self.camera_feed(math.inf)  # the plant's first frame is drawn, so its picture went to the ring
        if not self.pictures.written:
            why = self.pictures.error or "the renderer handed the kit no picture (its `tap` or `raw` wasn't called)"
            raise RuntimeError(f"{self.sheet.id}: the camera's first picture didn't reach the ring: {why}")

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        # the robot's volume and its own files in the stack's out, as the world sees them: its side's in a match
        self.volume, self.out = volume_of(self.entity), out_of(self.entity)
        if self.RELAY_SOCKET is not None:
            self.relay = Relay(self.in_volume(self.RELAY_SOCKET))
        self.step_ns = round(model.opt.timestep * 1e9)
        layout = self.layout()  # where there is no memfd (Windows), a buffer of the plant's own: a body held with no devices
        self.tables = Tables.create(layout) if hasattr(os, "memfd_create") else Tables(layout, bytearray(layout.size), PLANT)

    @property
    def host(self) -> HostClient | None:
        """The physics process's side of the devices process (client.py's `HostClient`): the phase's, from `Met` until
        `close`, and None before and after."""
        phase = self.phase
        return None if isinstance(phase, (Bound, Closed)) else phase.host

    def start(self, case, seed: int) -> None:
        if not isinstance(self.phase, Bound):  # once, from the build (the class's text)
            raise refused(type(self).__name__, "start", self.phase)
        self._check_pictures()
        evidence.opened(Path(self.out, JUDGED), case)
        if self.joint is not None:  # a match's: the world boots both robots at once (`JointBoot`)
            self.joint.arrive(self, case, seed)
            return
        with _failed_boot_told():
            self._boot(seed)

    def _boot(self, seed: int) -> None:
        """A lone robot's boot, to the world's clock at the episode's 0 (the module's text)."""
        self._meet(seed)
        host = self.phase.host
        host.power_on()
        self._to(Booting(host, 0))  # through the boot, the physics' clock is the world's
        while True:
            self._check_boot()
            if self.booted(host):
                break
            if self.data.time > self.boot_limit_s:
                raise BootFailed(f"not booted after {self.boot_limit_s:g} s; exits {host.exits}")
            self.control(float(self.data.time))  # each step as an episode's, so a kit's own per-step physics runs too
            diverged.step(self.model, self.data)
        held = bool(os.environ.get(HOLD))
        self._boot_ended(held)
        _mark_booted(self.data.time)
        if held:
            self._hold()  # the robot runs on, a step at a time as in the boot, until the seal's mark
            self._open_gap()  # and from the seal's mark to the episode's first step, the gap's
        self.data.time = 0.0  # the episode's first step sets its moment on the wall

    def _to(self, phase: Phase) -> Phase:
        """The one move of `phase` (the class's text), refused by name where `_NEXT` doesn't hold it."""
        if type(phase) not in _NEXT[type(self.phase)]:
            raise no_move(type(self).__name__, self.phase, phase)
        self.phase = phase
        return phase

    def _check_boot(self, when: str = "in the boot") -> None:
        """Until the ready line, the boot fails by name on what fails any robot's: a devices process that failed, the
        launcher's going, and a unit that exited, with the end of its log. A unit of the robot's own that should end
        (`Unit.ends`: a spawner) may, with 0. RTB's relay (a reference unit) may not: it ends with the run."""
        host = self.phase.host
        host.check()
        whose = "" if self.joint is None else f"side {self.entity}'s "
        if host.launcher_gone:
            raise BootFailed(f"{whose or 'the '}robot's launcher has gone, {when}")
        if host.exits:
            may_end = {unit.name for unit in self.REALTIME.units if unit.ends}
            died = {name: code for name, code in host.exits.items() if code != 0 or name not in may_end}
            if died:
                logs = "\n".join(f"{name}: {host.log(name)[-1500:].decode('utf-8', 'replace')}" for name in died)
                raise BootFailed(f"{whose}units exited {when}: {died}\n{logs}")

    def _boot_ended(self, held: bool) -> None:
        """The boot's end: under the seal the hold on the boot's clock, else the gap's window."""
        if held:
            self._to(Holding(self.phase.host, self.phase.anchor_ns))
        else:
            self._open_gap()

    def _open_gap(self) -> None:
        """The gap's window, from here to the episode's first step (the module's text)."""
        host = self.phase.host
        host.open_gap()
        self._to(Gap(host))

    @property
    def in_episode(self) -> bool:
        """From the episode's first step (`advance`) on: the boot's steps and the seal's hold are not the episode's."""
        return isinstance(self.phase, Episode)

    def _meet(self, seed: int) -> None:
        """The devices process made (`HostClient`, on the robot's volume) and met with the robot's launcher, before its
        power-on."""
        reference = bool(self.options.get("relay"))
        if self.stall is not None and (os.environ.get(HOLD) or not reference):
            raise RuntimeError("the stall fault is a test's: it is refused in a sealed world and on a run without RTB's relay")
        if (why := self.unavailable()) is not None:
            raise RuntimeError(f"{self.sheet.id}: {why}")
        from .client import HostClient

        host = HostClient(self.REALTIME, self.DEVICES, self.tables, self.devices_config(seed), step_ns=self.step_ns,
                          root=self.volume, reference=reference, boxes=self.mailboxes())
        self._to(Met(host))  # before the meet, so a meet that fails leaves the host for `close`
        host.meet()

    def in_volume(self, path: str) -> str:
        """A path in the robot's volume as its own container has it (under ROOT: a relay's socket a unit is started
        with), as the world reaches it (under `volume`)."""
        if not path.startswith(f"{ROOT}/"):
            raise ValueError(f"{path} is not in the robot's volume, {ROOT}")
        return self.volume + path[len(ROOT):]

    def _hold(self) -> None:
        """The seal's setup, after the boot and before the ready line (the module's text): `hold`, of this robot alone."""
        hold([self], self.model, self.data, self.control)

    @_failed_boot_told()
    def before_ready(self) -> None:
        """Under the seal, at the ready line: the gap so far as the gate will judge it. One it would void is a boot that
        failed (`BootFailed`), so no solver is started, and paid for, on a run that's void already. What of the gap comes
        after this, the gate judges at the end with the rest."""
        from .gate import gap_failures

        self._alive()
        if (host := self.host) is not None:
            if (found := gap_failures(host.gap_so_far(), self.REALTIME.limits, 0.0)):
                raise BootFailed(f"{found[0]['failure']}: {found[0]['why']}")
            if host.launcher_gone:  # learned of by that ask, as a process that died in the gap is
                raise BootFailed("robot_gone: the robot's launcher went before the ready line")
        self._alive()

    def _alive(self) -> None:
        """Before the ready line, a devices process that failed fails the boot (the module's text); after it the gate says."""
        if (host := self.host) is not None:
            host.check()

    def control(self, t: float) -> None:
        """Before each physics step, through the boot and the episode: the step waits for its moment on the wall
        (`advance`), but in a match, whose one pacer has advanced both robots' hosts before either's control
        (`JointBoot.control`). The kit's `sense_body` is before the wait, and its `step_body` last."""
        self.sense_body()
        if self.joint is None:
            self.advance(t)
        if (relay := self.relay) is not None:
            relay.flush()  # a line a full socket held goes now; one a gone link loses is counted (`report`)
        self.step_body(self.moment_at(t))
        self.steps += 1

    def advance(self, t: float) -> None:
        """The host advanced to the step at `t`: it waits for the step's moment on the wall. The episode's first step sets
        that moment: now, or in a match the moment the world's one pacer set for both robots (`JointBoot.origin`)."""
        phase = self.phase
        if not isinstance(phase, (Booting, Holding, Episode)):  # no clock: the gap's, once a run, or one with no host
            phase = self._first_step(phase, t)
        phase.host.advance(self._moment(phase, t).t_ns)
        if self.stall is not None and type(phase) is Episode:
            self.stall.hold(t)  # the next step starts late by the hold, and the report's lag says so

    def _first_step(self, phase: Phase, t: float) -> Episode:
        """The episode's first step, from the gap: its window ends before the anchor is taken. Out of the gap `advance`
        has no clock to wait on (before power-on, or after close), and is refused."""
        if type(phase) is not Gap:
            raise refused(type(self).__name__, "advance", phase)
        phase.host.close_gap()
        origin = (time.monotonic_ns() - step_at(t, self.step_ns) * self.step_ns if self.joint is None
                  else self.joint.origin(t))
        return self._to(Episode(phase.host, origin - phase.host.t0))

    device_failure: dict | None = None  # a terminal failure measured on the plant side, on the host clock

    def failed(self) -> bool:
        host = self.host
        return (self.device_failure is not None or (host is not None and host.failed is not None) or
                (self.pictures is not None and self.pictures.failed > 0))

    def judged(self, limits=None, report: dict | None = None) -> dict:
        """The gate's verdict (gate.py) on the run so far, by the robot's `Limits` or by `limits` (a sweep's, which puts `lag_ms`
        out of the way to see what else would fire), on the host's `report`, asked for if not given."""
        from .gate import judge, seen

        phase = self.phase
        if not isinstance(phase, Episode):  # the gate judges an episode, and none has begun
            raise refused(type(self).__name__, "judged", phase)
        report = phase.host.report() if report is None else report
        report = {**report, **self._camera()}  # what only the physics process has
        if self.device_failure is not None and not report.get("devices_failed"):
            report["devices_failed"] = self.device_failure
        clock_s = _host_clock()
        host_wait, robot_cpu = _samples(report, clock_s, measured(self.out) / ROBOT_CPU)
        robot = self.REALTIME if limits is None else replace(self.REALTIME, limits=limits)
        return judge(report, robot, phase.anchor_ns, host_wait, host_clock_s=clock_s, robot_cpu=robot_cpu,
                     **seen(self.out, report))  # the stall canary's lines and the agent's container's samples

    def _camera(self) -> dict:
        """The camera's own report as `camera` (rtb/mujoco/eye.py's `Eye.report`), as the plant's report has it. Nothing
        for a robot with no camera, or on a plant that draws none."""
        return {} if self.camera_report is None else {"camera": self.camera_report()}

    def report(self) -> dict:
        """The kit's `own_report`, then its relay's counts (`relay`, the class's text)."""
        out = self.own_report()
        relay = self.relay
        if relay is not None and (relay.lost or (self.RELAY_REPORTS_SENT and relay.sent)):
            out["relay"] = relay.report()
        return out

    def own_report(self) -> dict:
        """The gate's verdict, in the result as `plant.gate`: a void one makes the trial's record invalid (rtb/trial/classify.py); with
        the stall fault set, `plant.stall`, which marks the run (the module's text); and in a match, `plant.control_ms`,
        the longest the kit's own control took in a step of the episode (`JointBoot`), the robot's part of the world's
        step, which the gate's `worst.lag_ms`, the world's, cannot tell. What voids the run, the gate's verdict or its
        camera's (rtb/core/voids.py), is written beside it too (`JUDGED`), for the machine's keeper (evidence.py),
        saying whether a fault of RTB's own was set in it."""
        phase = self.phase
        if not isinstance(phase, Episode):  # no episode ran: a boot that failed included
            return {}
        stall = {} if self.stall is None else {"stall": {"ms": self.stall.ms, "at_s": list(self.stall.at_s),
                                                         "made": self.stall.made}}
        report = phase.host.report()
        ready_s = phase.anchor_ns // 1_000_000_000
        control = [took for second, took in report.get("control", ()) if second >= ready_s]
        gate = self.judged(report=report)
        pictures = {} if self.pictures is None else {"pictures": self.pictures.report()}
        evidence.judged(Path(self.out, JUDGED), gate, report, phase.anchor_ns, faulted=self.stall is not None,
                        voids=camera_voids({**self._camera(), **pictures}), camera=self._camera().get("camera"))
        return {"gate": gate, **stall, **({"control_ms": max(control)} if control else {}), **pictures}

    def save(self, out_dir) -> None:
        """The host's report, `realtime.json`, from the power-on (none for a boot that failed before it), and the units'
        logs, in the robot's `robot/` it is given (rtb/record). The client's phase says it: in a match the world powers
        both on before either kit moves (`JointBoot`)."""
        from .client import ClientPhase

        if (host := self.host) is not None:
            if host.phase is ClientPhase.POWERED:
                (Path(out_dir) / "realtime.json").write_text(json.dumps(host.report()), encoding="utf-8")
            host.save_logs(Path(out_dir))

    def close(self) -> None:
        if self.pictures is not None:
            self.pictures.close()
        if self.relay is not None:
            self.relay.close()
        if (host := self.host) is not None:
            host.close()
        self._to(CLOSED)
        if self.tables is not None:
            self.tables.close()


def hold(kits: list[RealtimeKit], model, data, control) -> None:
    """The seal's setup, after the boot and before the ready line (the module's text): the robots run on, each step as the
    boot's (`control`, then the step), until the seal marks `AGENT_SET` in the stack's out, looked for every HOLD_LOOK_S
    of the physics: a lone robot's, or a match's two under its one mark. What fails a boot still does
    (`RealtimeKit._check_boot`), looked for before the mark, since the gate judges deaths only from the gap on, which
    starts at the mark; a seal that hasn't marked it in HOLD_LIMIT_S ends the world."""
    mark, began = Path(WORLD_OUT, AGENT_SET), data.time
    look = began
    while True:
        if data.time >= look:
            for kit in kits:
                kit._check_boot("in the seal's setup, before the ready line")
            if mark.exists():
                return
            if data.time - began > HOLD_LIMIT_S:
                raise RuntimeError(f"the seal didn't mark {AGENT_SET} in {HOLD_LIMIT_S:g} s after the boot")
            look = data.time + HOLD_LOOK_S
        control(float(data.time))
        diverged.step(model, data)


def _mark_booted(t: float) -> None:
    """The boot's end in the stack's out, by which its stack tells the machine's keeper it is up (rtb/trial/stack.py)."""
    if os.path.isdir(WORLD_OUT):
        Path(WORLD_OUT, BOOTED).write_text(f"{t:.3f}\n", encoding="ascii")


class JointBoot:
    """A match's two robots on the real-time host, against one world (the module's text): one boot and one pacer.

    **The boot.** The plant starts each kit (`boot`), in turn, each in a thread of its own: a kit's `start` runs what it
    does before the base's boot (a Microduck's settling, a LeKiwi's servos held) and then waits, at its arrival here
    (`arrive`), so the world's physics is stepped by one start at a time. With both arrived, the world meets both
    robots' launchers, powers both on, one after the other, and steps the physics on the wall clock, each step both
    kits' (`control`), until both have booted: the base's boot, for both at once, under the larger of their limits. Then
    the gap's window opens for both, the stack's mark of the boot's end goes in its out once, the physics' clock starts
    again at 0, and each kit's start goes on to its end in its own thread. A robot that fails the boot fails it for both:
    the world ends by name before any solver has seen either, and the stack is tried again whole. Under the seal (`HOLD`)
    the mark of the boot's end is followed by the seal's setup of both agents, the world stepping both robots as in the
    boot (`hold`), until its one mark for both (`AGENT_SET`); the gap's window then opens for both, so both are released
    at one moment, the ready line.

    **The pacer.** Each kit's host keeps its own clock, from its own power-on (`HostClient.t0`), and paces each step at a
    moment on it (`RealtimeKit.advance`). In a match both moments are one: the world's 0 is one moment on the monotonic
    clock, the later power-on through the boot and the episode's first step after it (`origin`), and each kit's
    anchor is that moment on its own host's clock. Before each physics step both hosts are advanced, the first waiting
    for the moment on the wall and the second finding it come, and only then does each kit's own control run, each timed
    on its own (`HostClient.note_control`): a host's `step` is the world's whole step, both kits' work in it, and its
    `control` is its own kit's alone."""

    def __init__(self, kits: list[RealtimeKit], model, data):
        self.kits, self.model, self.data = kits, model, data
        self._arrived = {id(kit): threading.Event() for kit in kits}
        self._released = threading.Event()
        self._failed: BaseException | None = None
        for kit in kits:
            kit.joint = self

    def arrive(self, kit: RealtimeKit, case, seed: int) -> None:
        """A kit's start, at the base's boot (the class's text): it waits for the joint boot's end, and fails with it."""
        self._arrived[id(kit)].set()
        self._released.wait()
        if self._failed is not None:
            raise BootFailed(f"the other robot's boot failed: {self._failed}")

    def boot(self, case, seed: int, pool, park=None) -> None:
        """Both robots booted (the class's text), each kit's start in a thread of `pool`."""
        with _failed_boot_told():
            self._boot(case, seed, pool, park)

    def _boot(self, case, seed: int, pool, park) -> None:
        def control(t):
            if park is not None:
                park()
            self.control(t)

        starts = []
        try:
            for kit in self.kits:  # in turn: each kit's own start steps the one world until it arrives
                starts.append(pool.submit(kit.start, case, seed))
                while not self._arrived[id(kit)].wait(0.05):
                    if starts[-1].done():
                        starts[-1].result()  # it raised before it arrived
                        raise RuntimeError("a kit's start returned without its boot")
            for kit in self.kits:
                kit._meet(seed)
            hosts = [kit.phase.host for kit in self.kits]
            for host in hosts:
                host.power_on()
            origin_ns = max(host.t0 for host in hosts)  # the later power-on: neither steps before its own
            for kit, host in zip(self.kits, hosts):
                kit._to(Booting(host, origin_ns - host.t0))
            booted: set[int] = set()
            limit_s = max(kit.boot_limit_s for kit in self.kits)
            while len(booted) < len(self.kits):
                for kit, host in zip(self.kits, hosts):
                    kit._check_boot()
                    if id(kit) not in booted and kit.booted(host):
                        booted.add(id(kit))
                if self.data.time > limit_s:
                    raise BootFailed(f"not both booted after {limit_s:g} s; exits "
                                     f"{ {kit.entity: kit.host.exits for kit in self.kits} }")
                control(float(self.data.time))
                diverged.step(self.model, self.data)
            held = bool(os.environ.get(HOLD))
            for kit in self.kits:
                kit._boot_ended(held)
            _mark_booted(self.data.time)
            if held:  # both run on, the world stepping both, until the seal's one mark for both agents
                hold(self.kits, self.model, self.data, control)
                for kit in self.kits:
                    kit._open_gap()
            if park is not None:
                import mujoco

                park()
                mujoco.mj_forward(self.model, self.data)
            self.data.time = 0.0  # the episode's first step sets the world's 0 (`origin`)
        except BaseException as e:
            self._failed = e
            raise
        finally:
            self._released.set()
            for start in starts:
                try:
                    start.result()
                except BaseException:
                    if self._failed is None:
                        raise

    def origin(self, t: float) -> int:
        """The world's t = 0 on the monotonic clock in the episode: set by the first host advanced at its first step (`t`),
        and the other's from that one's anchor."""
        for kit in self.kits:
            if isinstance(phase := kit.phase, Episode):
                return phase.host.t0 + phase.anchor_ns
        step_ns = self.kits[0].step_ns  # both's: two of one kit, in one world's physics
        return time.monotonic_ns() - step_at(t, step_ns) * step_ns

    def control(self, t: float) -> None:
        """Before each physics step (the class's text): both hosts advanced to the step's moment, then each kit's own
        control, timed on its own."""
        for kit in self.kits:
            kit.advance(t)
        for kit in self.kits:
            began = time.perf_counter_ns()
            if kit.step_divider == 1 or step_at(t, kit.step_ns) % kit.step_divider == 0:
                kit.control(t)
            took_ns = time.perf_counter_ns() - began
            kit.phase.host.note_control(kit.moment_at(t).t_ns, took_ns)


def _host_clock() -> float | None:
    """The VM's wall clock less Windows', as the stack measured it at its start (`HOST_CLOCK`, rtb/trial/stack.py): 0 where the
    host wrote none (not a Windows host's), None where it couldn't measure it."""
    path = Path(WORLD_OUT, HOST_CLOCK)
    if not path.exists():
        return None if Path(WORLD_OUT, HOST_WAIT).exists() else 0.0
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("offset_s")
    except ValueError:
        return None


def _samples(report: dict, clock_s: float | None, robot_cpu: Path) -> tuple[list | None, list | None]:
    """The host's samples (gate.py): a Windows host's of its wait for the VM's CPUs (`HOST_WAIT` in the stack's out,
    on Windows' clock, which `clock_s` puts on the VM's) and the robot's cgroup's (`ROBOT_CPU`, at `robot_cpu`: the
    keeper's, `measured`), each once one is past the last second's middle, so the last seconds are seen:
    HOST_WAIT_LATE_S at the most. None for a file the host doesn't write."""
    after_s = report["t0_wall_ns"] / 1e9 + report["seconds"][-1][0] + 0.5
    files = {HOST_WAIT: Path(WORLD_OUT, HOST_WAIT), ROBOT_CPU: robot_cpu}
    shift = {HOST_WAIT: clock_s or 0.0, ROBOT_CPU: 0.0}
    deadline = time.monotonic() + HOST_WAIT_LATE_S
    while True:
        got = {name: _lines(path) if path.exists() else None for name, path in files.items()}
        if time.monotonic() > deadline or all(lines is None or (lines and lines[-1]["t"] + shift[name] >= after_s)
                                              for name, lines in got.items()):
            return got[HOST_WAIT], got[ROBOT_CPU]
        time.sleep(0.2)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.endswith("}")]


class RealtimeWire(Wire):
    """The robot's own network is its wire: the solver's client reaches the robot's programs, and the world carries nothing.
    A kit's wire module subclasses it as `Wire`, its `KIT_LINK`'s."""

    logs_commands = False
    binds = False

    def __init__(self, host: str = "0.0.0.0"):
        super().__init__(host)
        self.cut_file: Path | None = None

    def attach(self, plant, robot: str = "robot") -> None:
        if getattr(plant, "record_dir", None) is not None:  # the trial's folder, by `python -m rtb.trial`
            self.cut_file = Path(plant.record_dir) / cut_of(robot)  # the trial's folder, where the cutter looks

    def cut(self) -> None:
        super().cut()
        if self.cut_file is not None:
            self.cut_file.parent.mkdir(parents=True, exist_ok=True)
            # the machine's boot clock, which the host's cutter reads too (`/proc/uptime`): the cut's delay is one clock's
            self.cut_file.write_text(f"{time.clock_gettime(time.CLOCK_BOOTTIME):.3f}\n", encoding="ascii")

    def waiting(self) -> bool:
        return False

    def receive(self, ep, plant) -> None:
        """Nothing: the solver's traffic reaches the robot's programs."""

    def send(self, ep, plant) -> None:
        """Nothing: the robot's programs send their own."""

    def address(self) -> dict:
        return {}
