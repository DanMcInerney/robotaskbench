"""The plant interface: commands in, observations out, privileged truth for the referee.

Every engine implements `Plant`. Agents (scripted references, or an outside runtime through the bridge) only call
`command` and read `observe`; the runner alone reads `truth`. A real robot's driver implements the same calls,
without `truth`.

Commands are dicts: {"verb": "move_to_point", "x": 1.0, "y": 2.0}. Speed commands expire after `ttl_s` unless renewed,
so a silent agent stops the robot.

A case's robots are addressed by their entity name, and `robot` is the solver's: the methods that act on a robot take it
as `robot`, defaulting to the solver's, so a plant with one robot need not know it.

What a plant reads before its `reset` builds the world is given to it when it is made (`rtb.engines.plant_factory`'s
`make(**setup)`): an engine takes the settings it has (MuJoCo's `record_dir` and `streams_exchanged`) and they stay
fixed, so none can arrive after the reset has read it.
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
    external_clock = False  # the device's state timestamp owns deadlines on hardware
    streams_exchanged: bool = False  # a match's two robots each on the other's noise stream, where an engine has one each

    @abstractmethod
    def reset(self, case: Case, seed: int) -> dict:
        """Build the world for this case and seed; return the first observation."""

    @abstractmethod
    def command(self, cmd: dict, robot: str = "robot") -> dict:
        """Accept or refuse a command: {"ok": bool, "reason": str | None}."""

    @abstractmethod
    def step(self, dt: float) -> None:
        """Advance simulated time by dt: physics, controllers and movers."""

    @abstractmethod
    def observe(self, robot: str = "robot") -> dict:
        """What the robot senses: t, pose estimate, its sensors, the active command's status."""

    @abstractmethod
    def truth(self) -> State:
        """Privileged state for the referee: every entity's position and radius, and contacts."""

    def look_for(self, reach: dict[str, float]) -> None:
        """The entities the case's `in_view` checks and an in-process agent look for, each with the farthest it looks
        (m), told once after `reset`: the truth then carries the robot's cameras by name (`cameras`) and the lines of
        sight from each to them (`sight`). An engine that has none ignores it, and there `in_view` never holds."""

    @property
    @abstractmethod
    def capabilities(self) -> set[str]:
        ...

    def refuse(self, cmd: dict, robot: str = "robot") -> str | None:
        """Why the robot refuses a command before trying it, or None. A kit checks its own commands (rtb/kits)."""
        return refuse_reason(cmd, self.capabilities)

    def body(self, robot: str = "robot"):
        """The engine's own object for one robot, for the code that reaches past this interface (a kit's pilot, the
        lines of sight, the spectators). An engine with nothing to reach has none."""
        raise NotImplementedError(f"the {self.engine} plant has no body to reach")

    def lag_line_s(self, robot: str = "robot") -> float:
        """The most the world may lag the wall's clock in a run of this robot before the run is flagged, and void where
        no gate of the real-time host judges the world (rtb/core/clock.py): its robot's own line, or LAG_FLAG_S."""
        return LAG_FLAG_S

    def interface(self, robot: str = "robot") -> dict | None:
        """A kit's own interface (its commands and the tools' text), or None for RTB's generic verbs."""
        return None

    def agent_obs(self, obs: dict) -> dict:
        """What a client may read of an observation. The plant keeps more for the harness (a camera frame's `t`, which
        the bridge records as seen); a product whose stream carries no capture time drops it here."""
        return obs

    @property
    def links(self) -> Mapping:
        """Each solver's product wire a client drives its robot over, by entity, read-only: none on an engine with no
        wire (rtb/core/runner.py's match reads which sides a client drives)."""
        return MappingProxyType({})

    def pace(self, wait) -> None:
        """Over the robot's wire, told once after `reset` (rtb/core/bridge.py): `wait(s)` returns at the moment the
        episode serves simulated time s on the wall clock, so an onboard program serving the solver's own client
        wakes at its own pace, not in a burst at each control step (LeKiwi's host). Optional."""

    def settle(self) -> None:
        """Finish asynchronous work accepted during play before taking the verdict."""

    def failed(self, *, realtime: bool = False) -> bool:
        """Whether to end the episode now. The plant report carries the cause for adjudication."""
        return False

    def report(self, robot: str = "robot") -> dict:
        """Engine-specific facts for one robot's result (start-up phases, camera frame costs, yield events): a lone
        solver's, or one side's of a match. Optional."""
        return {}

    def save(self, out_dir: Path) -> None:
        """Save the engine's own record of the episode in the trial's record `out_dir` (LeKiwi's bus log), each robot's
        in its `robot/` (rtb/record). Optional."""

    def close(self) -> None:
        pass
