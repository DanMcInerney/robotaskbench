"""The plant: commands in, observations out, and the truth for the referee alone. Each engine implements it. A solver
reaches only `command` and `observe`.

`robot` is the entity a call is for, the solver's by default. What an engine must know before its `reset` is given to it
when it is made (`rtb.engines.plant_factory`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from .case import Case
from .checks import State
from .clock import LAG_FLAG_S
from .commands import refuse_reason


class Plant(ABC):
    engine: str = "?"
    on_wall_clock = False  # a robot's own computer has booted and runs on, so its world waits for nobody
    streams_exchanged: bool = False  # each robot of a match on the other's noise stream
    adapters: Mapping = MappingProxyType({})  # each robot's own object, by entity, where the engine has them

    @abstractmethod
    def reset(self, case: Case, seed: int) -> dict:
        """Build the world, and return the first observation."""

    @abstractmethod
    def command(self, cmd: dict, robot: str = "robot") -> dict:
        """Take or refuse a command: {"ok": bool, "reason": str | None}."""

    @abstractmethod
    def step(self, dt: float) -> None:
        """Advance simulated time by dt."""

    @abstractmethod
    def observe(self, robot: str = "robot") -> dict:
        """What the robot senses: t, its own pose estimate, its sensors, how its command goes."""

    @abstractmethod
    def truth(self) -> State:
        """For the referee alone: every entity's position and radius, and the contacts."""

    def look_for(self, reach: dict[str, float]) -> None:
        """Told once after `reset`: whom the checks look for, each with the farthest it looks (m). The truth then has
        the lines of sight from the robot's cameras to them, or else `in_view` never holds."""

    def radio_los_fn(self):
        """A `radio.LosCallback` for the robots' radio; None where nothing stands in its way."""
        return None

    @property
    @abstractmethod
    def capabilities(self) -> set[str]:
        ...

    def refuse(self, cmd: dict, robot: str = "robot") -> str | None:
        """Why the robot refuses a command before trying it. A kit checks its own."""
        return refuse_reason(cmd, self.capabilities)

    def body(self, robot: str = "robot"):
        """The engine's own object for a robot, for code that reaches past this interface."""
        raise NotImplementedError(f"the {self.engine} plant has no body to reach")

    def lag_line_s(self, robot: str = "robot") -> float:
        """How far the world may lag the wall clock in a run of this robot before the run is flagged."""
        return LAG_FLAG_S

    @property
    def links(self) -> Mapping:
        """Each solver's product wire that a client drives its robot over, by entity."""
        return MappingProxyType({})

    def pace(self, wait) -> None:
        """Told once after `reset`, for a robot driven over its wire: `wait(s)` returns when simulated time s comes on
        the wall clock, so a program on the robot wakes at its own pace and not in a burst at each step."""

    def before_ready(self) -> None:
        """Told once, before anyone pays for a solver: it raises if the run is void already."""

    def settle(self) -> None:
        """Finish what was accepted during play, before the verdict."""

    def failed(self, *, realtime: bool = False) -> bool:
        """Whether to end the episode now."""
        return False

    def report(self, robot: str = "robot") -> dict:
        return {}

    def save(self, out_dir: Path) -> None:
        """Save the engine's own record of each robot, in the trial's `robot/`."""

    def close(self) -> None:
        pass
