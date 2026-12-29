"""`rtb check FILE [--play]`: whether a bench file is sound: each entry's trials by place and id, and the N/A.

With `--play` the house plays every trial of it, and a trial it did not do, or whose goal already held when the task was
given, is named. The exit code is 0, 1 for either of these, 2 where a trial could not be judged, or 130 after a
Ctrl-C."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..exits import Exit
from . import bench as B
from .report import plural as _n


@dataclass(frozen=True)
class Checked:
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
        """The trials whose goal already held when the task was given."""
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
        for (entry, robot), trials in by.items():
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


def check(file: str | Path | dict | B.Bench, *, play: bool = False, out: str | Path | None = None,
          limit_s: float | None = None, time_scale: float | None = None,
          robot: str | None = None, seed: int | None = None) -> Checked:
    bench = B.requested(file, limit_s, time_scale, robot=robot, seed=seed)
    planned = tuple(B.plan(bench, solver=B.REFERENCE if play else None))
    if not play:
        return Checked(bench, planned)
    from .run import run

    return Checked(bench, planned, run(bench, solver=f"{B.HOUSE}:{B.REFERENCE}", out=out))
