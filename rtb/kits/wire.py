"""A product's own network protocol in front of a served episode, so the product's real client library drives the robot.

`python -m rtb.trial --wire HOST` opens the kit's wire at HOST beside the bridge (`rtb/core/bridge.py`). The wire turns the
product's packets into the kit's commands, through `Side.command` as the bridge's `command` does, and the robot's
reports into the product's packets. It reads only what the agent may read (`Plant.agent_obs`), so it can say nothing the
bridge would not. Packets are read between control ticks, every 50 ms, where the bridge's requests land too, so an
answer waits for the next tick. The bridge stays for the harness's own calls: `status`, and `close` to declare the
task done. A kit that runs the product's own onboard program is the exception: the program speaks for itself, so the
wire carries nothing between ticks. LeKiwi's host binds the product's ports itself, and the wire only tells the kit
where (`attach`, before the episode is made); it sends its own observations, up to 30 a second. The Crazyflie's
firmware answers each packet the kit's radio carries to it every simulated millisecond, as its own tasks get to it. As
the SDK sees it, on RTB's recording of itself (tests/recordings, on this machine's loopback, without the seal's radio
link; `rtb dev conform` prints the figures): cflib's link pings take 3.4 and 4.4 ms at the median and the 95th percentile
(n = 338), a parameter's read, write or table item 3.5 and 4.6 ms (n = 888), a log table item or block control 3.5
and 4.7 ms (n = 580), and the supervisor's state 3.5 and 5.1 ms (n = 81) (21 November, on its firmware, on ARM64,
where the firmware runs under QEMU).

When the agent's part ends (its close, or the limit), the bridge cuts the wire (`Wire.cut`): the link then carries
nothing either way, as the prompt tells the agent (rtb/box/task.py's `close_note`), and the robot is judged through
the hold window on its own. The Crazyflie's drops the client's datagrams and sends nothing back (no ACK); the
real-time host's cutter takes the agent's container off the robot's network, whose own stays up (the TurtleBot3's, the
Pupper's, LeKiwi's: `RealtimeWire`, rtb/hosts/realtime/kit.py).

A kit with a wire keeps it in `rtb/kits/<name>_wire.py`: its `Wire`, a subclass of `Wire` below (LeKiwi's ZeroMQ host:
`rtb/robots/lekiwi/wire.py`; the Crazyflie's CRTP over UDP: `rtb/robots/crazyflie/wire.py`; the TurtleBot3's ROS 2 over
Fast DDS, from ROBOTIS's programs in the robot's own container on the episode's network:
`rtb/robots/turtlebot3/wire.py`), and `KIT_LINK`, the one `KitLink` that says all RTB asks of the robot's link. This
module reads `KIT_LINK` and nothing else of the wire module's. No field of a `KitLink` has a default, so a robot can't
be given another's figures because one was left out or misspelt: its wire module fails to import, and what asks for its
link fails with it. Only a kit with no wire module has no link. A wire module imports what only the world image has (ROS
2, Linux's own calls) only when its `Wire` is made, so `has_wire`, `about` and `carries_camera` work on any host.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

from . import is_kit

if TYPE_CHECKING:
    from ..hosts.realtime import Realtime


class Wire(ABC):
    """One product's protocol, bound at `host` on the product's own ports. Each declares `logs_commands`: whether the
    agent's commands reach the robot through the episode (`Side.command`), and so its command log, which a replay
    feeds back; where they do not, the result's `commands_sent` is null (`Side.commands_logged`)."""

    logs_commands: bool  # every wire's own, with no default
    binds = True  # it binds the product's ports at its host; a real-time robot's wire binds none (its robot's programs do)

    def __init__(self, host: str):
        self.host = host
        self.is_cut = False  # the episode has ended: the link carries nothing either way

    @abstractmethod
    def cut(self) -> None:
        """The agent's part of the episode is over (its close, or the limit: `Side.ended`); the bridge calls this
        once, then. From now on nothing the client sends reaches the robot and nothing of the robot's reaches the
        client, as when the robot's network is gone, while the world runs on through the hold window. Every product's
        wire drops its traffic its own way, calling this first (`is_cut`)."""
        self.is_cut = True

    def attach(self, plant, robot: str = "robot") -> None:
        """Before the episode is made: tell the plant (a kit whose onboard program binds the product's ports itself,
        LeKiwi's host), for the solver `robot` (a lone solver's, or a match's side's). Default nothing."""

    @abstractmethod
    def waiting(self) -> bool:
        """A packet has arrived and not been read, or the client has connected (the episode's clock starts at the first)."""

    @abstractmethod
    def receive(self, ep, plant) -> None:
        """Every packet waiting, run as the product would: commands through the solver's side (`ep.solver.command`)."""

    @abstractmethod
    def send(self, ep, plant) -> None:
        """After a control tick: what the product sends of its own (replies, state, video)."""

    @abstractmethod
    def address(self) -> dict:
        """Where the product listens, for the ready line: {name: "host:port"}."""

    def close(self) -> None:
        """Release the product's ports."""


@dataclass(frozen=True)
class Link:
    """The radio between the agent's computer and the robot, as the seal lays it on each container's interface with
    Linux's netem: each direction's delay and its jitter (normal), the share of packets lost, and the rate, which also
    keeps the packets in order, as the radio does (netem reorders jittered packets without one)."""

    delay_ms: float
    jitter_ms: float
    loss_pct: float
    rate_mbit: float

    def netem(self) -> list[str]:
        """The link as `tc qdisc ... netem` arguments."""
        args = ["delay", f"{self.delay_ms:g}ms"]
        if self.jitter_ms:
            args += [f"{self.jitter_ms:g}ms", "distribution", "normal"]
        if self.loss_pct:
            args += ["loss", f"{self.loss_pct:g}%"]
        return [*args, "rate", f"{self.rate_mbit:g}mbit"]


# A good indoor Wi-Fi link, RTB's assumption and not measured on a product: 3 ms each way (a ping of about 6 ms),
# jittered by 1.5 ms, and one packet in a thousand lost (802.11 resends a frame until it is acknowledged, so most of
# a weak link's losses arrive as delay), at 50 Mbit/s, which a robot's video uses a tenth of.
WIFI = Link(delay_ms=3.0, jitter_ms=1.5, loss_pct=0.1, rate_mbit=50.0)


@dataclass(frozen=True)
class CameraStream:
    """A camera stream beside the product's link, served unless the case's robot options turn it off (`option`:
    false) or switch the camera off: on TCP `port` at the robot's address, on a radio of its own (`link`, which the
    seal lays on that port's traffic), and told to a sealed agent in `about`."""

    option: str
    port: int
    link: Link
    about: str


@dataclass(frozen=True)
class Tolerance:
    """How near the wire must come to a recording of the real robot (`rtb dev conform`, rtb/conform/check.py): the median
    and the 95th percentile of each group of replies' latency may differ by `median_ms` and `p95_ms`, and a stream's
    rate by `rate_pct`; a figure differs when it is off by more than that and the two runs' 95% intervals for it do
    not meet, and a figure too few replies bound is reported unchecked. Reply strings, error codes and what the robot
    offers must match exactly."""

    median_ms: float
    p95_ms: float
    rate_pct: float


# A robot on Wi-Fi, RTB's assumption until a robot is recorded: a latency a solver could not tell from the link's own
# jitter (15 ms on the median is five Wi-Fi delays of `WIFI`, and the p95 twice that), and a stream within a tenth of
# its rate.
WIFI_TOLERANCE = Tolerance(median_ms=15.0, p95_ms=30.0, rate_pct=10.0)


@dataclass(frozen=True, kw_only=True)
class KitLink:
    """What a robot's wire module declares of its product's link, as its `KIT_LINK`. No field has a default, so what a
    robot hasn't got is said too: no camera on its link (`camera_on_link=False`), no stack (`realtime=None`).

    - `wire`: the product's protocol, made at the episode's host.
    - `about`: what a sealed agent is told of the link and of the client library it has, from the robot's options (a
      camera the case switches off) and the case's look (the lens its pictures are drawn through).
    - `realtime`: the robot's stack on the real-time host, or None for a robot that isn't on it. A robot there is
      reached on its own container's network, so its wire binds no port (`Wire.binds`), and any other robot is reached
      on its wire's. A declaration where the two disagree is refused.
    - `radio`: the link's radio, which the seal lays on the episode's network: `WIFI`, or its own.
    - `camera_on_link`: whether the link carries the robot's camera. A sealed agent sees only through the robot's
      links, so a robot whose camera is on none of them has no camera there.
    - `camera_stream`: a stream of the camera beside the link, on a port and a link of its own (the Crazyflie's, RTB's
      own stream for its camera deck), or None. It is on unless the case turns it off, or the camera (the function
      `camera_stream`), and with it on the robot's camera is on its links.
    - `tolerance`: how near the wire must come to a recording of the real robot (`rtb dev conform`, rtb/conform):
      `WIFI_TOLERANCE`, or its own.
    - `task_bands_s`: a real-time kit's own time bands, for the tasks whose reruns spread wider than its
      `Realtime.time_band_s`, by task (a category, as a case gives it). Most kits have none.
    - `port_of`: the port of each side of a match on one host, for a wire that is also made at a port (`wire(host,
      port)`), or None for one whose port is fixed (`match_wires`)."""

    wire: type[Wire]
    about: Callable[[dict, str], str]
    realtime: Realtime | None
    radio: Link
    camera_on_link: bool
    camera_stream: CameraStream | None
    tolerance: Tolerance
    task_bands_s: Mapping[str, float]
    port_of: Callable[[str], int] | None

    def __post_init__(self) -> None:
        if self.wire.binds != (self.realtime is None):
            raise ValueError(f"{self.wire.__module__}: " + (
                "its wire binds no port, so it is a robot's on the real-time host, and `realtime` is None"
                if self.realtime is None else
                "`realtime` puts it on the real-time host, where its container has its ports, and its wire binds its own"))


def kit_link(robot: str) -> KitLink | None:
    """The one lookup of a robot's link, which everything below goes through: its wire module's `KIT_LINK`
    (`rtb/robots/<robot>/wire.py`), a universal ROS 2 wire for any imported L1 robot package (`traits.yaml`), or
    None for a robot with no interface (e.g. the fake plant's `point`). A wire module that can't import what it needs,
    or has no `KIT_LINK`, fails as it is: read as a robot with no wire, it would run on another robot's assumptions,
    or nothing."""
    if not is_kit(robot):
        from ..core.categories import imported_traits, is_imported_robot

        if is_imported_robot(robot):
            traits = imported_traits(robot)
            bridge = (traits.bridge or "ros2").lower() if traits is not None else "ros2"
            if bridge in ("ardupilot", "px4", "px4_sitl", "mavlink"):
                from ..bridges.mavlink_wire import mavlink_kit_link

                return mavlink_kit_link(robot)
            if bridge == "lerobot":
                from ..bridges.lerobot_zmq_wire import lerobot_kit_link

                return lerobot_kit_link(robot)
            if bridge == "http":
                from ..bridges.http_wire import http_kit_link

                return http_kit_link(robot)
            from ..bridges.imported_ros2_wire import imported_kit_link

            return imported_kit_link(robot)
        return None
    name = f"rtb.robots.{robot}.wire"
    try:
        module = import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
        return None
    return module.KIT_LINK


def link(robot: str) -> Link:
    """The radio of the robot's link; Wi-Fi's for a robot with no wire."""
    declared = kit_link(robot)
    return WIFI if declared is None else declared.radio


def tolerance(robot: str) -> Tolerance:
    """How near the robot's wire must come to a recording of the real robot; a Wi-Fi robot's for one with no wire."""
    declared = kit_link(robot)
    return WIFI_TOLERANCE if declared is None else declared.tolerance


def realtime(robot: str) -> Realtime | None:
    """What the robot's kit declares of its stack on the real-time host, or None for a robot that isn't on it."""
    declared = kit_link(robot)
    return None if declared is None else declared.realtime


def task_bands(robot: str) -> dict[str, float]:
    """The robot's own time bands, by task (`KitLink.task_bands_s`)."""
    declared = kit_link(robot)
    return {} if declared is None else dict(declared.task_bands_s)


def relayed(case, *, sealed: bool = False, house: tuple[str, ...] = ()):
    """The case as RTB hosts it, the one rule for a robot on the real-time host. RTB's own driving of such a robot goes through the robot's relay (`relay:
    true`): the kit's `reference_units`, RTB's own node on the robot's computer, which takes the robot's commands from
    RTB's tools, a pilot's or a replay's, and does with them what the owner's own tools do, as the sheet says. An
    unsealed run, RTB's own hosting, has it on every real-time robot. A sealed run has it only on the robots driven
    by the house (`house`: their entities) or the world's scripts. A solver in its box reaches
    its robot only through the robot's own interfaces, from its login, so a sealed case that asks for the relay on a
    solver's robot is refused. Any other robot's case is as it is."""
    robots = []
    for robot in case.robots:
        if realtime(robot.name) is not None:
            if not sealed or robot.role == "scripted" or robot.entity in house:
                robot = robot.model_copy(update={"options": {**robot.options, "relay": True}})
            elif robot.options.get("relay"):
                raise ValueError(f"{case.id} with {robot.name}: a sealed run has no relay on a solver's robot (`relay`)")
        robots.append(robot)
    return case if robots == case.robots else case.model_copy(update={"robots": robots})


def camera_stream(robot: str, options: dict) -> CameraStream | None:
    """The robot's camera stream (`KitLink.camera_stream`) with these robot options, or None: a robot that
    has one streams in every case, unless the case turns the stream off (its option false) or switches the camera off
    (`camera: false`), which leaves nothing to stream."""
    declared = kit_link(robot)
    stream = None if declared is None else declared.camera_stream
    if stream is None or options.get("camera") is False:
        return None
    return stream if options.get(stream.option, True) is True else None


def carries_camera(robot: str, options: dict) -> bool:
    """Whether the robot's links carry its camera's frames, with these robot options: its product's link does
    (`KitLink.camera_on_link`), or its camera stream, where the options leave it on (`camera_stream`)."""
    declared = kit_link(robot)
    return declared is not None and (declared.camera_on_link or camera_stream(robot, options) is not None)


def wire_class(robot: str) -> type[Wire] | None:
    """The kit's `Wire` class, without binding its ports, or None for a robot that has none."""
    declared = kit_link(robot)
    return None if declared is None else declared.wire


def world_ros(robot: str) -> bool:
    """Whether this robot uses the world's ROS 2 participant (a dedicated computer has its own)."""
    from ..bridges.imported_ros2_wire import ImportedRos2Wire

    cls = wire_class(robot)
    return cls is not None and issubclass(cls, ImportedRos2Wire)


def has_wire(robot: str) -> bool:
    """Whether the kit has a wire (without binding its ports)."""
    return wire_class(robot) is not None


def logs_commands(robot: str) -> bool:
    """Whether the agent's commands on the robot's wire pass through the episode's command log (`Wire.logs_commands`),
    without binding its ports."""
    return wire_class(robot).logs_commands


def about(robot: str, options: dict, look: str = "basic") -> str:
    """What a sealed agent is told of the product's link and the client library it has (`KitLink.about`), and of
    its camera stream where these robot options leave it on, under the case's `look` (rtb/core/case.py's `Look`)."""
    stream = camera_stream(robot, options)
    return kit_link(robot).about(options, look) + ("" if stream is None else " " + stream.about)


def wire_for(robot: str, host: str) -> Wire | None:
    """The kit's wire, bound at `host`, or None for a robot that has none."""
    cls = wire_class(robot)
    return None if cls is None else cls(host)


def match_wires(robot: str, hosts: dict[str, str]) -> dict[str, Wire] | None:
    """A match's wire for each side, bound at its host (`hosts`, by side), or None for a robot that has none. One rule
    for the port: each side's is the kit's own port, as a lone solver's is, so a sealed agent finds its robot at
    `ROBOT_HOST` on the port its prompt names, the sides being at two addresses; two sides given one host can't share a
    port, so each takes the one its side has there (`KitLink.port_of`: the Crazyflie's a 19850, b 19851). A
    wire that binds nothing (`binds`: a real-time robot's, whose own container serves it) takes any host."""
    declared = kit_link(robot)
    if declared is None:
        return None
    cls, port_of = declared.wire, declared.port_of
    shared = cls.binds and len(set(hosts.values())) < len(hosts)
    if shared and port_of is None:
        raise ValueError(f"{robot}'s wire has one port, so a match's two sides take two hosts, got {hosts}")
    wires: dict[str, Wire] = {}
    try:
        for side, host in hosts.items():
            wires[side] = cls(host, port_of(side)) if shared else cls(host)
    except BaseException:
        for w in wires.values():
            w.close()
        raise
    return wires
