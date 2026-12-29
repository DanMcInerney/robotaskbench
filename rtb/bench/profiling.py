"""`rtb doctor --profile`: a machine's first trials of each robot, so that its keeper counts that robot's trials by what
they used here and not by the most they could. An idle solver runs in the robot's first case, one trial and then twice
as many each round while the keeper has room."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ..hosts.room import MachineUnready
from ..install import needs
from ..install.doctor import Line, good, warn
from ..keeper import client as keeper

IDLE_COMMAND = ["sleep", "5"]  # the world runs on to its case's limit


def idle():
    from ..box.solver import Solver
    from ..trial.trial import IMAGES

    return Solver(name="idle", image=IMAGES["agent"], command=IDLE_COMMAND, internet=False)


def profile(robots: list[str] | None = None) -> list[Line]:
    """A line for each robot, with what ran or why it stopped."""
    from ..box.share import Share
    from ..core.case_arg import CaseArg
    from ..core.pairs import first_for
    from ..core.world import REPO
    from ..trial import trial as T
    from .run import run

    lines = []
    for kit in needs.robots(robots):
        path = first_for(kit)
        if path is None:
            continue
        case = str(Path(path).resolve().relative_to(REPO))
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
                got = run(body, solver=idle(), out=Path(out) / "run", say=_quiet)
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
    """Nothing: the rounds are said."""
