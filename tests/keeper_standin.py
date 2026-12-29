"""A keeper in a test's own process, in the place of the machine's (tests/conftest.py's `keeper_here`): the real state,
room rule and door (rtb/keeper) on a machine made up for the test, with stand-ins for what a keeper does to Docker and
for the renderers that a trial with a camera asks for."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from rtb.keeper import placing
from rtb.keeper.keeper import Keeper
from rtb.keeper.kinds import Kinds
from rtb.keeper.room import Machine
from rtb.keeper.serve import Server


class KeeperHere:
    """A DGX Spark's twenty CPUs of two kinds, CPUs 0 and 12 a GPU's interrupts', 128 GB with 110 free and 500 GB of
    disk, which the test may change (`look`).

    `removed` are the removals that its trials' owners asked for, each (trial, the names, or None for all of it).
    `looks` are the looks at a trial's disk, answered by `disk` (as rtb/keeper/disk.py's `look` would). `docker` is a
    test's model of Docker, if it has one (tests/daemon.py), which removes what the keeper is asked to. `renderers` are
    the devices whose renderer a trial asked for; a test of a renderer's own start sets `real_renderers`."""

    active: KeeperHere | None = None  # the running test's

    def __init__(self, folder: Path):
        self.folder, self.removed, self.looks, self.docker = folder, [], [], None
        self.renderers: list[str] = []
        self.real_renderers = False
        self.disk = lambda trial, names: {"sizes": {n: 0 for n in names}, "uncounted": [], "free": 500 * 2**30}
        self.kinds = Kinds(folder)
        self.keeper = Keeper(self.kinds)
        self.cores = tuple(placing.Core((cpu,), 0 if cpu % 10 >= 5 else 1, cpu in (0, 12)) for cpu in range(20))
        self.machine = Machine(self.cores, 0.0, 128.0, 110.0, 500.0)
        self.keeper.look(self.machine)
        self.server = Server(self.keeper, folder, self._remove, self.kinds.use_of, self._disk)

    def look(self, **changed) -> None:
        """The machine as the keeper now sees it (a field of room.py's `Machine` changed)."""
        self.machine = replace(self.machine, **changed)
        self.keeper.look(self.machine)

    def render(self, device: str, real) -> Path:
        """In the place of rtb/render/start.py's `ensure` (`real`): a socket at which nothing answers."""
        self.renderers.append(device)
        if self.real_renderers:
            return real(device)
        return self.folder / f"render-{device.replace(':', '')}.sock"

    def _remove(self, trial: str, only: list[str] | None):
        self.removed.append((trial, None if only is None else list(only)))
        if self.docker is not None:
            return self.docker.keeper_removes(trial, only)
        return list(only or []), []

    def _disk(self, trial: str, caps: dict[str, int], exact: bool) -> dict:
        self.looks.append((trial, list(caps)))
        return self.disk(trial, list(caps))

    @property
    def trials(self) -> dict[str, str]:
        """The state of each trial that it holds."""
        return {ident: str(trial.state) for ident, trial in self.keeper.trials.items()}

    def asked(self, trial: str):
        """What `trial` asked with (rtb/keeper/room.py's `Ask`), while the keeper holds it."""
        return self.keeper.trials[trial].ask
