"""What the references that work through a list of steps share: each is one generator of every tick's commands."""

from __future__ import annotations

from collections.abc import Iterator

from ..agents import Agent


class ScriptReference(Agent):
    """`_script` yields each tick's commands, reading that tick's `obs` and `truth` as it goes. Its place in the script
    is all it remembers of what it is doing."""

    name = "reference"
    privileged = True
    timeout_s = 8.0  # each wait to arrive gives up after this long, and the script goes on

    def _script(self) -> Iterator[list[dict]]:
        raise NotImplementedError

    def reset(self, case, world, obs):
        self.obs, self.truth, self.finished = obs, None, False
        self.script = self._script()

    def act(self, obs, truth=None):
        self.obs, self.truth = obs, truth
        for commands in self.script:
            return commands
        self.finished = True
        return []

    def _go(self, command: dict, timeout_s: float | None = None):
        """Sends a motion and waits until the robot has arrived. The next observation shows the command taken."""
        yield [command]
        until = self.obs["t"] + (self.timeout_s if timeout_s is None else timeout_s)
        while not self.obs.get("arrived") and self.obs["t"] < until:
            yield []

    def _wait(self, seconds: float):
        until = self.obs["t"] + seconds - 1e-9
        while self.obs["t"] < until:
            yield []
