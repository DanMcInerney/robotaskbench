"""A product's own network protocol in front of a served episode, so the product's real client library drives the robot.

A wire turns the product's packets into the kit's commands and the robot's reports into its packets, between control
ticks. A robot that runs its product's own program speaks for itself,
and its wire carries nothing. Each `rtb/robots/<name>/wire.py` has a `Wire` and a `KIT_LINK`, and imports what only the
world's image has when its `Wire` is made, so `has_wire` and `about` work on any host.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import TYPE_CHECKING

from ..robots import is_kit

if TYPE_CHECKING:
    from ..hosts.realtime import Realtime


# What a robot measures of itself and of what is round it. The rest of an observation (`pose`, `velocity`, `hand`,
# `arrived`...) is where the simulator has it, which a solver must never see.
MEASURED = frozenset({"t", "joints", "joint_vel", "odometry", "imu", "gps", "proximity", "bumper",
                      "force_torque", "scan", "camera"})


def measured(obs: dict) -> dict:
    """All that a robot's link may say of its observation."""
    out = {k: v for k, v in obs.items() if k in MEASURED}
    if isinstance(gps := out.get("gps"), dict):
        out["gps"] = {k: v for k, v in gps.items() if k != "enu_m"}  # a receiver knows latitude, not the world's axes
    return out


class Wire(ABC):
    """One product's protocol, on its own ports at `host`."""

    # whether commands go through the episode (`Side.command`), and so into the log that a replay feeds back
    logs_commands: bool
    world_ros = False  # served by the world's own ROS 2 participant
    attach_after_reset = False  # it needs the robots that the reset builds, where another's robot needs its ports first
    binds = True  # a real-time robot's wire binds no port: its robot's programs do

    def __init__(self, host: str):
        self.host = host
        self.is_cut = False

    def cut(self) -> None:
        """The agent's part is over: drop all traffic from now, as if the robot's network were gone."""
        self.is_cut = True

    def attach(self, plant, robot: str = "robot") -> None:
        """Tell the plant the ports, if its robot's onboard program binds them."""

    @abstractmethod
    def waiting(self) -> bool:
        """A packet waits, or the client has connected: the episode's clock starts at the first."""

    @abstractmethod
    def receive(self, ep, plant) -> None:
        """Run every waiting packet as the product would, commands through `ep.solver.command`."""

    @abstractmethod
    def send(self, ep, plant) -> None:
        """After a control tick: the product's replies, state and video."""

    @abstractmethod
    def address(self) -> dict:
        """{name: "host:port"}, for the ready line."""

    def close(self) -> None:
        """Release the product's ports."""


@dataclass(frozen=True)
class Link:
    """What the network between the agent's computer and the robot costs each packet (Linux's netem). It loses none."""

    delay_ms: float  # each way
    rate_mbit: float

    def netem(self) -> list[str]:
        """`tc qdisc ... netem` arguments."""
        # netem drops past 1,000 packets, 12 ms of a gigabit, where a computer's port makes the sender wait: hold 100 ms
        burst = int(self.rate_mbit * 1e6 * 0.1 / 8 / 1500)
        return ["delay", f"{self.delay_ms:g}ms", "rate", f"{self.rate_mbit:g}mbit",
                *(["limit", str(burst)] if burst > 1000 else [])]


WIFI = Link(delay_ms=3.0, rate_mbit=50.0)  # a good indoor link: a ping of about 6 ms (assumed)


@dataclass(frozen=True)
class Cable:
    """A wired network of the robot's own, for a maker's programs that find it by multicast, which a trial's network
    doesn't carry. It joins the robot and the solver's box, which is told of it (`ROBOT_INTERFACE`, `ROBOT_HOST`)."""

    network: str  # "192.168.123.0/24"
    robot: tuple[str, ...]  # its addresses, the first the one a solver is given
    solver: str
    link: Link = Link(delay_ms=0.2, rate_mbit=1000.0)


CABLE_IF = "eth1"


@dataclass(frozen=True)
class CameraStream:
    """A drone's camera beside its link: TCP `port` at the robot's address, over a radio of its own."""

    port: int
    link: Link


@dataclass(frozen=True, kw_only=True)
class KitLink:
    """What a robot's wire module declares: the first four for every robot, the rest for the few that have them."""

    wire: type[Wire]
    about: Callable[[dict], str]  # what a sealed agent is told of the link and its client library, by its options
    realtime: Realtime | None  # its stack on the real-time host, if it is there: its container then has its ports
    radio: Link  # laid on the episode's network
    camera_stream: CameraStream | None = None  # a solver sees through this or the link, never both
    # by category, where reruns spread wider than `Realtime.time_band_s`
    task_bands_s: Mapping[str, float] = field(default_factory=dict)
    cable: Cable | None = None

    def __post_init__(self) -> None:
        if self.wire.binds != (self.realtime is None):
            raise ValueError(f"{self.wire.__module__}: " + (
                "its wire binds no port, so it is a robot's on the real-time host, and `realtime` is None"
                if self.realtime is None else
                "`realtime` puts it on the real-time host, where its container has its ports, and its wire binds its own"))


def kit_link(robot: str) -> KitLink | None:
    """None for a robot with no interface. A wire module that can't be imported fails, and never passes for that."""
    if not is_kit(robot):
        from ..robots import imported_traits, is_imported_robot

        if is_imported_robot(robot):
            served = {"px4_sitl": "px4_wire", "ros2": "imported_ros2_wire"}[imported_traits(robot).bridge]
            return import_module(f"rtb.bridges.{served}").kit_link(robot)
        return None
    name = f"rtb.robots.{robot}.wire"
    try:
        module = import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
        return None
    return module.KIT_LINK


def realtime(robot: str) -> Realtime | None:
    """None if the robot isn't on the real-time host."""
    declared = kit_link(robot)
    return None if declared is None else declared.realtime


def relayed(case, *, sealed: bool = False, house: tuple[str, ...] = ()):
    """The case with `relay: true` on the real-time robots that RTB itself drives: all in an unsealed run, and in a
    sealed one the house's (`house`) and the world's scripts'. A sealed solver reaches its robot only through the
    robot's own interfaces, so a case that asks for the relay on it is refused."""
    robots = []
    for robot in case.robots:
        if realtime(robot.name) is not None:
            if not sealed or robot.role == "scripted" or robot.entity in house:
                robot = robot.model_copy(update={"options": {**robot.options, "relay": True}})
            elif robot.options.get("relay"):
                raise ValueError(f"{case.id} with {robot.name}: a sealed run has no relay on a solver's robot (`relay`)")
        robots.append(robot)
    return case if robots == case.robots else case.model_copy(update={"robots": robots})


def world_ros(robot: str) -> bool:
    """Whether the robot is on the world's ROS 2 participant, not on a computer of its own."""
    declared = kit_link(robot)
    return declared is not None and declared.wire.world_ros


def has_wire(robot: str) -> bool:
    return kit_link(robot) is not None


def wire_for(robot: str, host: str) -> Wire | None:
    declared = kit_link(robot)
    return None if declared is None else declared.wire(host)
