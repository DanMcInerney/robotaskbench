"""A keeper in a test's own process, in the machine's keeper's place (tests/conftest.py's `keeper_here`), for a test
that records Docker in a stack's or a seal's place: the real state, room rule and door (rtb/keeper/keeper.py, room.py,
serve.py) on a machine made up for the test, with nothing measured, and stand-ins for what a keeper does to Docker.

`KeeperHere.active` is the one the running test has, or None: a recorded Docker that models what an episode makes
(tests/test_seal_verdict.py's `_Daemon`) gives itself to it (`docker`), so that what the keeper is asked to remove
goes from that model.

It stands in for the tree's renderers too (rtb/render/start.py's `ensure`, which a trial with a camera calls before
anything of its own is made): a test with Docker a recorder starts no renderer's container and asks nothing of a GPU.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path


class KeeperHere:
    """`keeper_here`'s keeper: a DGX Spark's twenty CPUs of two kinds, CPUs 0 and 12 a GPU's interrupts', 128 GB with
    110 free and 500 GB of disk, which the test may change (`look`). What its trials' owners had it do is kept:
    `removed`, each (trial, the names asked for, or None for all of it), and `looks`, each look at a trial's disk,
    answered by `disk` (a dict as rtb/keeper/disk.py's `look` gives: by default nothing written and plenty free).
    `docker`, where a test gives one, is a model of Docker that removes what the keeper is asked to
    (`keeper_removes(trial, only)`: what it removed, and what it could not). `renderers` are the devices whose
    renderer a trial asked for (`render`); a test of the renderer's own start sets `real_renderers`."""

    active: KeeperHere | None = None

    def __init__(self, folder: Path):
        from rtb.keeper import placing
        from rtb.keeper.keeper import Keeper
        from rtb.keeper.kinds import Kinds
        from rtb.keeper.room import Machine
        from rtb.keeper.serve import Server

        self.folder, self.removed, self.looks, self.docker = folder, [], [], None
        self.renderers: list[str] = []
        self.real_renderers = False
        self.disk = lambda trial, names: {"began": time.monotonic(), "took": 0.0, "sizes": {n: 0 for n in names},
                                          "uncounted": [], "free": 500 * 2**30}
        self.kinds = Kinds(folder)
        self.keeper = Keeper(self.kinds)
        self.cores = tuple(placing.Core((cpu,), 0 if cpu % 10 >= 5 else 1, cpu in (0, 12)) for cpu in range(20))
        self.machine = Machine(self.cores, 0.0, 128.0, 110.0, 500.0)
        self.keeper.look(self.machine)
        self.server = Server(self.keeper, folder, self._remove, self.kinds.use_of, self._disk)

    def look(self, **changed) -> None:
        """The machine as the keeper now sees it: `others_cpus`, `free_gb`, `disk_free_gb`, ... (room.py's
        `Machine`)."""
        self.machine = replace(self.machine, **changed)
        self.keeper.look(self.machine)

    def render(self, device: str, real) -> Path:
        """In rtb/render/start.py's `ensure`'s place (`real`): the device kept, and its renderer's socket, at which
        nothing answers, with nothing started; or `real` itself, with the test's Docker, where the test sets
        `real_renderers`. A test sets that, not a patch of `ensure`, which its `monkeypatch` would put back after
        this is gone."""
        self.renderers.append(device)
        if self.real_renderers:
            return real(device)
        return self.folder / f"render-{device.replace(':', '')}.sock"

    def _remove(self, trial: str, only: list[str] | None):
        self.removed.append((trial, None if only is None else list(only)))
        if self.docker is not None:
            return self.docker.keeper_removes(trial, only)
        return list(only or []), []

    def _disk(self, trial: str, names: list[str]) -> dict:
        self.looks.append((trial, list(names)))
        return self.disk(trial, names)

    @property
    def trials(self) -> dict[str, str]:
        """The trials it holds, by id, each its state's name."""
        return {ident: type(trial.state).__name__ for ident, trial in self.keeper.trials.items()}

    def asked(self, trial: str):
        """What the trial `trial` asked with (rtb/keeper/room.py's `Ask`), while the keeper holds it."""
        return self.keeper.trials[trial].ask
