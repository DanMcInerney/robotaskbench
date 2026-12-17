"""`rtb check FILE`: whether a bench file is sound, and with `--play` whether the house does every trial of it.

    rtb check house-errands.yaml            # what the file comes to: each entry's trials on each robot, by place
                                            # and id (as `rtb up FILE --trial` takes them), and the N/A
    rtb check house-errands.yaml --play     # and the house plays every trial of it, on this machine or --on others

**Sound** is a file that reads, whose every entry is a case, a chain or a match RTB has, on robots RTB has, and whose
solver's fields are a solver's (rtb/bench/bench.py's `plan`; a seed is any number, or the case's own `dev` or
`test`): what it is not is refused by name, before anything runs, and nothing is written. A trial whose robot cannot
attempt its case is said as N/A, with why: it is planned, and runs nowhere.

**With `--play`** each trial is played as `rtb run` plays it (rtb/bench/run.py), with the house at its reference level
in every solver's place: a lone trial the house did not do is a task the file asks that its robot may not be able to
do, and is named. So is one it did by standing still, whose goal held as a task was given (rtb/core/runner.py's
`held_when_given`): a judgment of no robot, whatever plays it. Its code is 0 where the house did every lone trial and
every match was judged, 1 where it did not do one or one was no task, 2 where one could not be judged (a void every
time, a trial no machine could hold), and 130 where Ctrl-C drained or stopped the run, as `rtb run`'s. Whether doing
nothing fails a case is `rtb dev gates`'s, which plays the house idle as well, case by case.

Not built yet: `--write`, which would write each task's time limit, from what the house took, into the file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..exits import Exit
from . import bench as B
from .report import plural as _n


@dataclass(frozen=True)
class Checked:
    """A bench file checked (the module's text): the file, its trials, and with `--play` the run that played them."""

    bench: B.Bench
    trials: tuple[B.Planned, ...]
    run: object | None = None

    @property
    def na(self) -> list[B.Planned]:
        return [t for t in self.trials if t.na]

    @property
    def code(self) -> int:
        if self.run is None:
            return int(Exit.PASSED)
        if self.run.code == Exit.INTERRUPTED:
            return int(Exit.INTERRUPTED)
        rows = self.run.trials
        if not rows or all(t.na for t in self.trials) or any(r["outcome"] == "not judged" for r in rows):
            return int(Exit.NO_VERDICT)
        failed = any(r["outcome"] == "failed" for r in rows) or self.no_task
        return int(Exit.FAILED) if failed else int(Exit.PASSED)

    @property
    def no_task(self) -> list[str]:
        """With `--play`, flag each pre-satisfied goal once, even if every teammate saw it."""
        from ..core.runner import held_when_given

        out = []
        for row in self.run.trials if self.run is not None else ():
            if row["outcome"] == "passed":
                record = self.run.records[row["id"]]
                result = record.get("result") or {}
                sides = (result.get("sides") or {}).values() if row.get("roster") else [result]
                held = held_when_given([{"seed": record.get("seed"), **side} for side in sides])
                out.extend(f"{row['id']} ({where})" for where in dict.fromkeys(held))
        return out

    def said(self) -> str:
        """What the check found, in words."""
        matches = sum(t.match and not t.roster for t in self.trials)
        teams = sum(bool(t.roster) for t in self.trials)
        lone = len(self.trials) - matches - teams
        kinds = [_n(n, what) for n, what in ((lone, "lone trial"), (teams, "roster trial"), (matches, "match trial")) if n]
        out = [f"{self.bench.name} is sound: {' and '.join(kinds)} (its hash {self.bench.hash})"]
        for reason in sorted({t.worker_limitation for t in self.trials if t.worker_limitation}):
            out.append(f"  Unjudged with the standard worker: {reason}")
        by: dict[tuple[int, str], list[tuple[int, B.Planned]]] = {}
        for place, t in enumerate(self.trials):  # its place from 0 and its id, as `rtb up FILE --trial` takes either
            by.setdefault((t.entry, t.robot), []).append((place, t))
        for (entry, robot), trials in by.items():  # the entry's case by its id, a chain's made for it, where it has one
            labels = {t.label for _, t in trials}
            named = f" ({labels.pop()})" if len(labels) == 1 else f" ({len(labels)} chains)"
            out.append(f"  entry {entry}{named}, {robot}: {_n(len(trials), 'trial')}")
            previous = None
            for place, t in trials:
                if t.limit_s is not None and previous != (t.limit_s, t.task_limits_s):
                    previous = (t.limit_s, t.task_limits_s)
                    parts = " + ".join(f"{s:g}" for s in t.task_limits_s)
                    judging = t.limit_s - sum(t.task_limits_s)
                    detail = f" ({parts} s plus {judging:g} s judging)" if len(t.task_limits_s) > 1 else ""
                    out.append(f"    Limit {t.limit_s:g} s{detail}")
                out.append(f"    {place}: {t.id}")
        out += [f"  N/A: {t.id}: {'; '.join(t.na)}" for t in self.na]
        if self.run is not None:
            failed = [r for r in self.run.trials if r["outcome"] in ("failed", "not judged")]
            out.append("the house did every trial" if not failed else
                       "the house did not do: " + "; ".join(f"{r['id']} ({r['outcome']}: {r['why']})" for r in failed))
            if self.no_task:
                out.append("no task, its goal held as it was given: " + "; ".join(self.no_task))
            out.append(f"its run: {self.run.folder}")
        return "\n".join(out)


def check(file: str | Path | dict | B.Bench, *, play: bool = False, on=None, out: str | Path | None = None,
          limit_s: float | None = None, time_scale: float | None = None) -> Checked:
    """`rtb check FILE` (the module's text): the file checked, and with `play` its trials played by the house.
    `rtb.Refused` names what is wrong with it."""
    bench = B.requested(file, limit_s, time_scale)
    planned = tuple(B.plan(bench, solver=B.REFERENCE if play else None))
    if not play:
        return Checked(bench, planned)
    from .run import run

    return Checked(bench, planned, run(bench, solver=f"{B.HOUSE}:{B.REFERENCE}", on=on, out=out))
