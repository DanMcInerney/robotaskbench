"""What a test needs of the machine, which the test itself declares: the lane it runs in, and for one that boots a
stack the robots in it. tests/conftest.py deals the lanes by it, rtb/testing/reach.py splits the suite's parts and
picks `--merge`'s stack tests by it, and a test that declares no stack and asks the machine's keeper for room fails
(tests/conftest.py). Nothing here knows a test or a file by name. Until 30 November 2026 lists of names did, and they
had drifted: the TurtleBot3's camera's two stack tests had no lane, and its `rtb eval` test was in `sealhost`, the lane
of the runs that boot no stack.

A test declares it (`of`, in this order) by:
- `@pytest.mark.stack(lane="seal", robots=("pupper",))`, on a test that boots containers itself, or a file's
  `pytestmark`: the `Lane`, one of `STACKS`, and the robots whose own change can break it. None (`robots=()`) is a
  stand-in robot's: only shared code or the test's own file reaches it;
- its parameters, for a test parametrised by a robot that can't run here, which the world lane runs in a stack
  (rtb/testing/world_lane.py's `needed`): that robot's, unsealed;
- `@pytest.mark.linux`, for one that takes a plain world container where this isn't Linux;
- `@pytest.mark.xdist_group("realtime")`, for one that keeps step with the real clock and boots nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from . import world_lane


class Lane(StrEnum):
    """The lane families (tests/conftest.py says how many lanes each has, and why)."""

    SEAL = "seal"  # a sealed stack on the real-time host
    SEALHOST = "sealhost"  # a sealed run of a robot on this host: the Crazyflie, a stand-in
    BURGER = "burger"  # an unsealed stack of the TurtleBot3's
    STACK = "stack"  # any other unsealed stack
    LINUX = "linux"  # a plain world container
    REALTIME = "realtime"  # no container: the real clock


ROBOT_STACKS = frozenset({Lane.SEAL, Lane.BURGER, Lane.STACK})  # their tests boot a robot's container beside a world's
# What the parts with stacks hold (rtb/testing/reach.py): every test whose trials ask the machine's keeper for room
STACKS = ROBOT_STACKS | {Lane.SEALHOST}


@dataclass(frozen=True)
class Resources:
    """What a test needs: nothing to speak of, by default."""

    lane: Lane | None = None
    robots: frozenset[str] = frozenset()  # of a stack test: the robots whose own change reaches it

    @property
    def stack(self) -> bool:
        """Whether it runs with the stacks and not in the quick part: its trials may ask the machine's keeper for
        room, a sealed run of a robot with no container of its own among them."""
        return self.lane in STACKS

    @property
    def robot_stack(self) -> bool:
        """Whether it boots a robot's container, whose firmware must run on this machine."""
        return self.lane in ROBOT_STACKS


def of(item) -> Resources:
    """What a collected pytest item declares (the module's text). A wrong declaration is refused."""
    if (mark := item.get_closest_marker("stack")) is not None:
        return declared(item.nodeid, *mark.args, **mark.kwargs)
    if item.get_closest_marker("linux") is not None:
        return Resources(Lane.LINUX)
    if world_lane.needed(item):
        robots = frozenset(world_lane.item_robots(item))
        return Resources(Lane.BURGER if "turtlebot3" in robots else Lane.STACK, robots)
    group = item.get_closest_marker("xdist_group")
    return Resources(Lane.REALTIME if group is not None and group.args == ("realtime",) else None)


def declared(nodeid: str, lane: str = "", robots: tuple[str, ...] | None = None) -> Resources:
    """A `stack` marker's declaration, read."""
    from ..kits import DARK, KITS

    if lane not in STACKS or robots is None or not set(robots) <= {*KITS, *DARK}:
        raise ValueError(f"{nodeid}: a stack test says its lane, one of {', '.join(sorted(STACKS))}, and its robots, "
                         f"each a kit (or () for a stand-in's), not lane={lane!r}, robots={robots!r}")
    return Resources(Lane(lane), frozenset(robots))
