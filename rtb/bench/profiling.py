"""`rtb doctor --profile`: a machine's first trials of each robot, so that its keeper counts that robot's trials
from what they used here and not from the most they could (rtb/keeper/kinds.py's `unmeasured`).

For each robot with a shipped case: runs (rtb/bench/run.py) of its first case on this machine alone, with a solver in a
box that does nothing (`IDLE`), one trial and then twice as many each round, while the keeper has room for that many
and every trial of the round before counted. A void ends a robot's rounds: the keeper has lowered its target for it
(rtb/keeper/target.py), and what it measured stays. The solver's box has the default share: what is measured is the
world's and the robot's use, and a solver's guarantee is counted beside it by the room rule (rtb/keeper/room.py).

The doctor is handed `profile` by the command (rtb/__main__.py): nothing under rtb/install runs a trial.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ..core.ending import MachineUnready
from ..install import needs
from ..install.doctor import Line, first_pair, good, warn
from ..keeper import client as keeper

IDLE_COMMAND = ["sleep", "5"]  # it does nothing, and the world runs to its case's limit


def idle():
    """The solver that does nothing (the module's text), in the box image RTB runs solvers in."""
    from ..box.solver import Solver
    from ..trial.trial import IMAGES

    return Solver(name="idle", image=IMAGES["agent"], command=IDLE_COMMAND, internet=False)


def profile(robots: list[str] | None = None) -> list[Line]:
    """Run the rounds (the module's text) for each of `robots` (every robot, by default), printing each round as it
    ends. A line a robot: what ran, or why it stopped where the machine did not answer."""
    from ..box.share import Share
    from ..core.case_arg import CaseArg
    from ..core.world import REPO
    from ..trial import trial as T
    from .run import run

    lines = []
    for kit in needs.robots(robots):
        path = first_pair(kit)
        if path is None:
            continue
        case = str(Path(path).resolve().relative_to(REPO))
        # what each of its trials asks of the keeper, as the run's machine asks it (rtb/bench/machine.py)
        ask = T.Trial(CaseArg.from_root(case), 0, Path(os.devnull), robot=kit, players={"robot": T.SOLVER},
                      share=Share()).ask()
        T.build(robot=kit)
        n, ran = 1, []
        while True:
            try:
                room = keeper.holds(ask, most=n)["count"] or 0
            except MachineUnready as e:
                lines.append(warn(f"{kit}: not profiled past {ran or 'its start'}: {e}", "check that Docker answers"))
                break
            if room < n:
                break
            body = {"name": f"profile-{kit}", "robots": [kit], "pass_mark": 0.0,
                    "trials": [{"case": case, "seeds": list(range(n))}]}
            with tempfile.TemporaryDirectory(prefix="rtb-profile-") as out:
                got = run(body, solver=idle(), on=["here"], out=Path(out) / "run", say=_quiet)
            counted = sum(row["outcome"] != "not judged" for row in got.trials)
            ran.append(f"{n} at once, {counted} counted")
            print(f"  {kit}: {ran[-1]}", flush=True)
            if counted < n:
                break
            n *= 2
        if ran:
            lines.append(good(f"{kit} on {Path(path).stem}: {'; '.join(ran)}"))
    return lines


def _quiet(_: str) -> None:
    """A profile's run says nothing as it goes: its rounds are said."""
