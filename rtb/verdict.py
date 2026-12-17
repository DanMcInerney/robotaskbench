"""How `rtb dev play` and `rtb dev gates` end, of a lone solver's case and of a match, in this process and in the world lane's
stacks: one of three, each with its exit code (rtb/exits.py), as `rtb run`'s are.

- `Passed`: the run succeeded (a match's: a side won), or every gate held.
- `Failed`: it was judged, and didn't.
- `NoVerdict`: a run the machine voided, every time it was tried, so there is nothing to judge (`RunVoid`). Until 30
  November 2026 a lone solver's was exit 1, a failure to whatever read the code, and a match's gates' exit 2.

`judged` is the one way to make one, so no command can read a void run's record as a pass or a failure.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass

from .core.runner import RunVoid, refuse_void
from .exits import Exit


COUNTED = ("agent", "seed", "success", "time_to_success_s")  # of a run's result, what is said of one beside a void one


@dataclass(frozen=True)
class Passed:
    record: dict  # what the command prints: the run's result, or the gates'


@dataclass(frozen=True)
class Failed:
    record: dict


@dataclass(frozen=True)
class NoVerdict:
    void: RunVoid
    record: dict | None  # the void run's own, where it was played once and its record kept


Verdict = Passed | Failed | NoVerdict


def judged(play: Callable[[], dict], passed: Callable[[dict], bool]) -> Verdict:
    """What `play` gave, judged by `passed` if its runs counted. `play` raises `RunVoid` for a run that voided every
    time it was tried, or gives the record of one played once, which says it was void."""
    record = None
    try:
        record = play()
        refuse_void(record)
    except RunVoid as e:
        return NoVerdict(e, record)
    return Passed(record) if passed(record) else Failed(record)


def told(verdict: Verdict) -> Exit:
    """The verdict on the command's output: its record on stdout, and a void on stderr, why nothing is judged, with
    how the runs beside it that counted ended (`RunVoid.counted`). Its exit code."""
    if verdict.record is not None:
        print(json.dumps(verdict.record, indent=2))
    match verdict:
        case Passed():
            return Exit.PASSED
        case Failed():
            return Exit.FAILED
        case NoVerdict(void):
            print(f"rtb: a run was void every time it was tried, so nothing is judged: {json.dumps(void.voids)}",
                  file=sys.stderr)
            if void.counted:
                rows = [{k: r[k] for k in COUNTED if k in r} for r in void.counted]
                print(f"rtb: the runs beside it that counted, not judged without it: {json.dumps(rows)}",
                      file=sys.stderr)
            return Exit.NO_VERDICT
