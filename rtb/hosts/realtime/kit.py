"""The base of a real-time kit: its adapter, `RealtimeKit`, and its wire, `RealtimeWire`. A run goes:
1. Boot (`boot_together`): meet the robot's launcher, power on, and step the physics on the wall clock until `booted`.
2. Hold (`_hold`), only under the seal: the robot runs on until the seal has set up the agent's side, off the solver's
   clock.
3. Gap, while the episode is made and the agent resets: the robot runs on, and the gate judges it apart.
4. Episode (`begin_episode`), from the ready line: the physics' clock starts again at 0, and each step waits for its
   moment on the wall.
5. Cut: the host's cutter takes the agent off the robot's network, and the robot runs on through the hold window.

A process of its own (devices.py) answers the robot's device calls from tables it shares with the plant (`layout`): a
late step makes their values old, never an answer late. Two robots of one world boot together and keep one clock
(`control_together`).
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ...core import aside
from ...core.ending import ending_of, tell
from ...core.voids import camera_voids
from ...kits.base import KitAdapter, refuse
from ...kits.picture_ring import Crossing
from ...kits.wire import Wire
from ...mujoco import diverged
from . import (
    AGENT_SET,
    BOOTED,
    HOLD,
    HOST_CLOCK,
    HOST_WAIT,
    JUDGED,
    PICTURES,
    RELAY_SOCKET,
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
from .tables import PLANT, Layout, Tables

if TYPE_CHECKING:
    from .client import HostClient

# The seal's hold: how often the world looks for its mark, in the physics' seconds, and how long it waits at most
HOLD_LOOK_S, HOLD_LIMIT_S = 0.05, 300.0
DOUBT_NS = 3_000_000_000  # how long after something the gate may void a run by it is asked: the samples of that second are in
HOST_WAIT_LATE_S = 3.0  # how long the gate waits for the host's samples of the last second: one comes each second


@dataclass(frozen=True, slots=True)
class Moment:
    """A physics step's start: its number, from 0 at power-on and again at the episode's first step, and its moment on
    the host's clock."""

    step: int
    t_ns: int


def step_at(t: float, step_ns: int) -> int:
    """The number of the physics step that starts at `t` on MuJoCo's clock, a float sum of steps, which drifts. A time a
    quarter of a step or more off is no step's start, and is refused."""
    step = round(t * 1e9 / step_ns)
    if abs(t * 1e9 - step * step_ns) * 4 >= step_ns:
        raise ValueError(f"no physics step of {step_ns} ns starts at {t!r} s")
    return step


@dataclass(frozen=True, slots=True)
class Clock:
    """The physics' clock on the wall: its 0 on CLOCK_MONOTONIC, one for every robot of a world, in the boot or in the
    episode. It is replaced whole, since a renderer's thread reads it (`shown_ns`)."""

    t0_ns: int
    episode: bool


@contextmanager
def _failed_boot_told() -> Iterator[None]:
    """A `BootFailed` that leaves it is told in the stack's out, whatever runs the world."""
    try:
        yield
    except BootFailed as failed:
        if os.path.isdir(WORLD_OUT):
            tell(Path(WORLD_OUT), ending_of(failed))
        raise


class RealtimeKit(KitAdapter):
    """A kit whose maker's programs run on the real-time host. A subclass sets `REALTIME` and gives
    `booted`, and `DEVICES` where the devices process has buses to answer. What its body does at each physics step is its `sense_body` and
    `step_body`, not `control`, and it takes its time from a `Moment`, never the physics' float."""

    REALTIME: Realtime
    # `relay`: an unsealed run, with RTB's relay to the robot too. Only `kits.wire.relayed` sets it.
    KIT_OPTIONS = frozenset({"relay"})
    STEP_NS: int | None = None  # the step its motors' loops are made for, where another would be wrong: `bind` refuses it
    boot_limit_s = 120.0  # wall seconds from power-on to `booted`, under load
    on_wall_clock = True  # device calls go on whatever the solver does
    # its device side's module, whose `make(layout, tables, devices_config)` gives the devices process its models
    DEVICES: str | None = None
    records = False  # a test's: the devices process keeps every packet on its buses
    SEALED = ""  # what a sealed run's solver does in place of the verbs that go through RTB's relay (`relayed`)
    tables = None  # the plant's side of them, rtb/hosts/realtime/tables.py's `Tables`
    RELAY_REPORTS_SENT = False  # RTB's relay on the robot is reported even with no line lost
    relay: Relay | None = None
    volume, out = ROOT, WORLD_OUT  # a lone robot's, until `bind` reads its entity (a match's side has its own)
    # A camera's pictures that cross to the robot's own computer (rtb/kits/picture_ring.py), in a volume the robot's
    # container can't write. The first must be there before power-on.
    pictures = None
    PICTURES_DEPTH = False  # where a case asks for depth, it crosses with the RGB, in the same slot
    PICTURES_RAW = False
    PICTURES_FIXED_SIZE = False  # the converter requires the renderer to match the first ring part
    host: HostClient | None = None  # the devices process, from the boot to `close`
    clock: Clock | None = None  # from power-on, but in the gap
    steps = 0  # its own steps (`control_dt`) taken from power-on: the boot's, the seal's hold's and the episode's
    boot_steps = 0  # those before the gap

    def layout(self) -> Layout:
        """The tables that the physics and the devices process share."""
        from .devices import module

        return module(self.DEVICES).layout() if self.DEVICES else Layout()

    def devices_config(self, seed: int) -> dict:
        return {"records": True} if self.records else {}

    def mailboxes(self):
        """The plant's side of the robot's `Mailbox` nodes (mailbox.py's `Boxes`), or None for a robot with none."""
        return None

    def relayed(self, line: bytes) -> dict | None:
        """A command as the `line` RTB's relay takes, which only an unsealed run has: its refusal, or None."""
        if not self.options.get("relay"):
            return refuse(f"RTB's own verb, on an unsealed run only: {self.SEALED}")
        why = self.relay.send(line)
        return refuse(why) if why else None

    @staticmethod
    def unavailable() -> str | None:
        if in_a_stack():
            return None
        return ("its programs run in a robot's container beside the world's: the world lane and the seal run it in a "
                "stack (rtb/trial/stack.py)")

    def set_down(self) -> None:
        """The body at rest in the world before its computer has power: what its devices hold then."""

    def booted(self, host) -> bool:
        """True once the robot is up, False while it boots; `BootFailed(why)` for a reason of this robot's own."""
        raise NotImplementedError

    def ring_pictures(self, crossing: Crossing):
        return None

    def camera_config(self, option):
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
            # a shared case can carry another robot's image size
            primary = self.pictures.parts[0]
            cfg.update(width=primary.width, height=primary.height)
        return {**cfg, "tap": self.pictures, "raw": self.PICTURES_RAW}

    @property
    def in_episode(self) -> bool:
        return self.clock is not None and self.clock.episode

    @property
    def anchor_ns(self) -> int:
        """The physics' 0 on the host's clock, whose own 0 is this robot's power-on."""
        return self.clock.t0_ns - self.host.t0

    def moment_at(self, t: float) -> Moment:
        step = step_at(t, self.step_ns)
        return Moment(step, self.anchor_ns + step * self.step_ns)

    def shown_ns(self, t: float) -> int | None:
        """The instant a picture of the episode's time `t` shows, on CLOCK_MONOTONIC; None out of the episode. Called on
        the renderer's thread, so the clock is read once."""
        clock = self.clock
        if clock is None or not clock.episode:
            return None
        return clock.t0_ns + step_at(t, self.step_ns) * self.step_ns

    def sense_body(self) -> None:
        """The kit's own work before the step's wait: what its devices answer from meanwhile."""

    def step_body(self, moment: Moment) -> None:
        """The kit's own work after the step's wait, for the step that starts at `moment`."""

    def _check_pictures(self) -> None:
        if self.pictures is None or self.camera_feed is None:  # no camera, or a plant that draws none: no ring
            return
        self.camera_feed(math.inf)  # the plant's first frame is drawn, so its picture went to the ring
        if not self.pictures.written:
            why = self.pictures.error or "the renderer handed the kit no picture (its `tap` wasn't called)"
            raise RuntimeError(f"{self.sheet.id}: the camera's first picture didn't reach the ring: {why}")

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.volume, self.out = volume_of(self.entity), out_of(self.entity)
        self.relay = Relay(self.in_volume(RELAY_SOCKET))
        self.step_ns = round(model.opt.timestep * 1e9)
        own = self.step_ns * self.step_divider  # beside a robot with another step, the world's is a part of its own
        if self.STEP_NS is not None and own != self.STEP_NS:
            raise ValueError(f"{self.sheet.id} steps at {self.STEP_NS / 1e6:g} ms, not {own / 1e6:g} ms")
        layout = self.layout()  # where there is no memfd (Windows), a buffer of the plant's own: a body held with no devices
        self.tables = Tables.create(layout) if hasattr(os, "memfd_create") else Tables(layout, bytearray(layout.size), PLANT)

    def start(self, case, seed: int) -> None:
        self.boot_together([self], self.model, self.data, case, seed, self.control)

    @staticmethod
    @_failed_boot_told()
    def boot_together(kits: list[RealtimeKit], model, data, case, seed: int, control) -> None:
        """Takes the robots of one world from off to the gap, `control` before each step of its physics. Two boot as
        one: neither has power before both have met their hosts, and one that fails, fails both."""
        for kit in kits:
            kit.set_down()
            kit._check_pictures()
        for kit in kits:
            kit.meet(case, seed)
        for kit in kits:
            kit.host.power_on()
        clock = Clock(max(kit.host.t0 for kit in kits), episode=False)  # the last power-on: none steps before its own
        for kit in kits:
            kit.clock = clock
        booting, limit_s = kits, max(kit.boot_limit_s for kit in kits)
        while True:
            for kit in kits:
                kit.check_boot()
            booting = [kit for kit in booting if not kit.booted(kit.host)]
            if not booting:
                break
            if data.time > limit_s:
                raise BootFailed("; ".join(f"{kit._whose}not booted after {limit_s:g} s; exits {kit.host.exits}"
                                           for kit in booting))
            control(float(data.time))
            diverged.step(model, data)
        if os.path.isdir(WORLD_OUT):  # on this mark the machine's keeper lets the next stack boot
            Path(WORLD_OUT, BOOTED).write_text(f"{data.time:.3f}\n", encoding="ascii")
        if os.environ.get(HOLD):
            _hold(kits, model, data, control)
        for kit in kits:
            kit.host.open_gap()
            kit.clock, kit.boot_steps = None, kit.steps
        data.time = 0.0

    def meet(self, case, seed: int) -> None:
        if (why := self.unavailable()) is not None:
            raise RuntimeError(f"{self.sheet.id}: {why}")
        from .client import HostClient

        self.host = HostClient(self.REALTIME, self.DEVICES, self.tables, self.devices_config(seed),
                               step_ns=self.step_ns, root=self.volume, reference=bool(self.options.get("relay")),
                               boxes=self.mailboxes())
        self.host.meet()

    @property
    def _whose(self) -> str:
        return "" if self.entity == "robot" else f"side {self.entity}'s "

    def check_boot(self, when: str = "in the boot") -> None:
        """Fails the boot on a devices process that failed, the launcher gone, or a unit that exited, but for one that
        should end (`Unit.ends`) and ended with 0."""
        host = self.host
        host.check()
        if host.launcher_gone:
            raise BootFailed(f"{self._whose or 'the '}robot's launcher has gone, {when}")
        may_end = {unit.name for unit in self.REALTIME.units if unit.ends}
        died = {name: code for name, code in host.exits.items() if code != 0 or name not in may_end}
        if died:
            logs = "\n".join(f"{name}: {host.log(name)[-1500:].decode('utf-8', 'replace')}" for name in died)
            raise BootFailed(f"{self._whose}units exited {when}: {died}\n{logs}")

    def in_volume(self, path: str) -> str:
        """Where the world reaches a path under ROOT, as the robot's own container has it."""
        if not path.startswith(f"{ROOT}/"):
            raise ValueError(f"{path} is not in the robot's volume, {ROOT}")
        return self.volume + path[len(ROOT):]

    @_failed_boot_told()
    def before_ready(self) -> None:
        """Under the seal, at the ready line: a gap the gate would void is a boot that failed, so no solver is started,
        and paid for, on it."""
        from .gate import gap_failures

        if (host := self.host) is None:  # its body alone (rtb/kits/quick.py)
            return
        gap = host.gap_so_far()  # the ask also learns of what died in the gap
        host.check()
        if found := gap_failures(gap, self.REALTIME.limits, 0.0):
            raise BootFailed(f"{found[0]['failure']}: {found[0]['why']}")
        if host.launcher_gone:
            raise BootFailed("robot_gone: the robot's launcher went before the ready line")

    def control(self, t: float) -> None:
        """Before each physics step of a lone robot, through the boot and the episode."""
        self.sense_body()
        self.advance(t)
        self.step(t)

    def advance(self, t: float) -> None:
        """Waits for the step's moment on the wall. The first step after the gap is the episode's 0."""
        if self.clock is None:
            begin_episode([self])
        self.host.advance(self.moment_at(t).t_ns)

    def step(self, t: float) -> None:
        self.relay.flush()  # a line a full socket held goes now; one a gone link loses is counted (`report`)
        self.step_body(self.moment_at(t))
        self.steps += 1

    @staticmethod
    def control_together(kits: list[RealtimeKit], t: float) -> None:
        """Before each physics step of a world with several robots: every host is advanced to the step's one moment, and
        only then does each kit whose own step it is work, timed on its own."""
        if kits[0].clock is None:
            begin_episode(kits)
        for kit in kits:
            kit.advance(t)
        for kit in kits:
            began = time.perf_counter_ns()
            if step_at(t, kit.step_ns) % kit.step_divider == 0:
                kit.sense_body()
                kit.step(t)
            kit.host.note_control(kit.moment_at(t).t_ns, time.perf_counter_ns() - began)

    device_failure: dict | None = None  # a terminal failure measured on the plant side, on the host clock
    voided: dict | None = None  # the verdict `_void` ended the episode by, which stays: a run cut short is never scored

    def failed(self) -> bool:
        host = self.host
        return (self.device_failure is not None or (host is not None and host.failed is not None) or
                (self.pictures is not None and self.pictures.failed > 0) or self._void())

    def _void(self) -> bool:
        """Whether the gate voids the run already. Asked when something came that may void it, once the machine's
        samples of that moment are in."""
        host = self.host
        if (host is None or host.doubt_ns is None or not self.in_episode
                or time.monotonic_ns() < host.doubt_ns + DOUBT_NS):
            return False
        verdict = self.judged(wait_s=0.0)
        if verdict["void"] is not None:
            self.voided = verdict
            return True
        host.doubt_ns = None
        return False

    def judged(self, report: dict | None = None, wait_s: float = HOST_WAIT_LATE_S) -> dict:
        """The gate's verdict on the run so far, after at most `wait_s` for the machine's samples of the last second."""
        from .gate import judge, seen

        report = self.host.report() if report is None else report
        report = {**report, **self._camera()}  # what only the physics process has
        if self.device_failure is not None and not report.get("devices_failed"):
            report["devices_failed"] = self.device_failure
        clock_s = _host_clock()
        host_wait, robot_cpu = _samples(report, clock_s, measured(self.out) / ROBOT_CPU, wait_s)
        return judge(report, self.REALTIME, self.anchor_ns, host_wait, host_clock_s=clock_s, robot_cpu=robot_cpu,
                     **seen(self.out, report, wait_s))  # the stall canary's lines and the agent's container's samples

    def _camera(self) -> dict:
        return {} if self.camera_report is None else {"camera": self.camera_report()}

    def report(self) -> dict:
        out = self.own_report()
        relay = self.relay
        if relay.lost or (self.RELAY_REPORTS_SENT and relay.sent):
            out["relay"] = relay.report()
        return out

    def own_report(self) -> dict:
        """The gate's verdict, and in a match `control_ms`, the longest the kit's own control took in a step. What voids
        the run goes in `JUDGED` too, for the machine's keeper."""
        if not self.in_episode:  # none ran: a boot that failed included
            return {}
        report = self.host.report()
        ready_s = self.anchor_ns // 1_000_000_000
        control = [took for second, took in report.get("control", ()) if second >= ready_s]
        gate = self.voided or self.judged(report=report)
        pictures = {} if self.pictures is None else {"pictures": self.pictures.report()}
        evidence.judged(Path(self.out, JUDGED), gate, camera_voids({**self._camera(), **pictures}),
                        self._camera().get("camera"))
        return {"gate": gate, **({"control_ms": max(control)} if control else {}), **pictures}

    def save(self, out_dir) -> None:
        if (host := self.host) is not None:
            if host.t0 is not None:
                (Path(out_dir) / "realtime.json").write_text(json.dumps(host.report()), encoding="utf-8")
            host.save_logs(Path(out_dir))

    def close(self) -> None:
        if self.pictures is not None:
            self.pictures.close()
        if self.relay is not None:
            self.relay.close()
        if self.host is not None:
            self.host.close()
            self.host = self.clock = None
        if self.tables is not None:
            self.tables.close()


def _hold(kits: list[RealtimeKit], model, data, control) -> None:
    """The seal's setup, after the boot: the robots run on until the seal marks `AGENT_SET` in the stack's out. What
    fails a boot still does, since the gate judges deaths only from the mark on."""
    mark, began = Path(WORLD_OUT, AGENT_SET), data.time
    look = began
    while True:
        if data.time >= look:
            for kit in kits:
                kit.check_boot("in the seal's setup, before the ready line")
            if mark.exists():
                return
            if data.time - began > HOLD_LIMIT_S:
                raise RuntimeError(f"the seal didn't mark {AGENT_SET} in {HOLD_LIMIT_S:g} s after the boot")
            look = data.time + HOLD_LOOK_S
        control(float(data.time))
        diverged.step(model, data)


def begin_episode(kits: list[RealtimeKit]) -> None:
    """The gap ends, and the episode's 0 is now, one moment for every robot."""
    for kit in kits:
        kit.host.close_gap()
    clock = Clock(time.monotonic_ns(), episode=True)
    for kit in kits:
        kit.clock = clock


def _host_clock() -> float | None:
    """The VM's wall clock less Windows': 0 on any other host, None where the stack couldn't measure it."""
    path = Path(WORLD_OUT, HOST_CLOCK)
    if not path.exists():
        return None if Path(WORLD_OUT, HOST_WAIT).exists() else 0.0
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("offset_s")
    except ValueError:
        return None


def _samples(report: dict, clock_s: float | None, robot_cpu: Path, wait_s: float) -> tuple[list | None, list | None]:
    """A Windows host's wait for the VM's CPUs, on Windows' clock, and the robot's cgroup's samples, each once one is
    past the last second's middle; None for a file the host doesn't write."""
    from .gate import lines_to_the_end

    deadline = time.monotonic() + wait_s
    return (lines_to_the_end(report, Path(WORLD_OUT, HOST_WAIT), deadline, clock_s or 0.0),
            lines_to_the_end(report, robot_cpu, deadline))


class RealtimeWire(Wire):
    """The robot's own network is its wire: the solver reaches its programs there, and the world carries nothing."""

    logs_commands = False
    binds = False

    def __init__(self, host: str = "0.0.0.0"):
        super().__init__(host)
        self.cut_file: Path | None = None

    def attach(self, plant, robot: str = "robot") -> None:
        if plant.record_dir is not None:
            self.cut_file = Path(plant.record_dir) / cut_of(robot)  # the trial's folder, where the cutter looks

    def cut(self) -> None:
        super().cut()
        if self.cut_file is not None:
            # the boot clock, which the host's cutter reads too: the cut's delay is one clock's
            aside.later(self._mark_cut, f"{time.clock_gettime(time.CLOCK_BOOTTIME):.3f}\n")

    def _mark_cut(self, line: str) -> None:
        self.cut_file.parent.mkdir(parents=True, exist_ok=True)
        self.cut_file.write_text(line, encoding="ascii")

    def waiting(self) -> bool:
        return False

    def receive(self, ep, plant) -> None:
        """Nothing: the solver's traffic reaches the robot's programs."""

    def send(self, ep, plant) -> None:
        """Nothing: the robot's programs send their own."""

    def address(self) -> dict:
        return {}
