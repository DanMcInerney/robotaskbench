"""How `rtb` ends: the one place for its exit codes (`Exit`), the refusal that has one (`Refused`), and an error's one
line (`said`).

Every command that judges something ends `PASSED` or `FAILED` only when it judged it. Whatever kept it from judging (a
refusal, a wrong command line, an error of RTB's own, runs the machine could not judge) ends `NO_VERDICT`, so a CI job
never reads RTB's fault as the robot's:

| command | 0 | 1 | 2 |
|---|---|---|---|
| `run` | the pass mark was met (a file of matches alone: every match was judged) | it wasn't | trials not judged could turn it, or nothing was judged |
| `check` | the file is sound; with `--play`, the house did every lone trial and every match was judged | with `--play`, the house did not do one, or one was no task | it isn't sound; with `--play`, a trial was not judged |
| `up` | the trial came up and ended, and its record counts | never | it did not come up, or its record does not count |
| `join` | it took the run's trials until the run was over | never | no run answered, the run refused this machine, it was unfit, or the run went away |
| `doctor`, `setup` | this machine has what was asked about | it lacks something | |
| `watch` | written | never | the folder lacks what it's made from |
| `robots`, `worlds`, `tasks`, `schema` | listed | never | |
| `dev play` | it succeeded (a match: a side won) | it didn't | every try was void, or the pair is N/A |
| `dev gates` | every gate held | one didn't | a run's every try was void, or the pair is N/A |
| `dev conform`, `dev replay` | nothing differs, or got worse | something does | |
| `dev validate` | every row holds | one got worse | recordings to measure aren't fetched |
| `dev chance` | every pair has its runs | never | a pair is short of runs: a sweep judges nothing |
| `dev pace` | every shipped pace is in what is required | one isn't | |
| `dev staleness` | the sweep ran | never | runs could not start |
| `dev test` | every part passed | one failed | |
| `dev export` | written | never | the folder lacks what it's made from |
| `dev baseline` | recorded | never | a pair wasn't: recording judges no run |

In every row, 2 is also a refusal, said in a line (with RTB_DEBUG=1, by its traceback), a wrong command line, or
an error of RTB's own, which prints its traceback.

The world's own process (`python -m rtb.trial`) ends as rtb/trial/world.py says, and `dev record` with its COMMAND's
own code (1 where no packet came). Any command stopped by Ctrl-C ends `INTERRUPTED`, in one line and no traceback,
once its runs have ended: `run` prints its report first.

It imports nothing of RTB's, so anything can raise a refusal."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from enum import IntEnum

MOST_SAID = 5  # of a bad document's faults, in its one line


class Exit(IntEnum):
    """`rtb`'s exit codes (the module's text)."""

    PASSED = 0  # done, and what it judged, if anything, passed
    FAILED = 1  # done, and what it judged did not pass
    NO_VERDICT = 2  # nothing was judged: a refusal, an error, voids; argparse's own code for a wrong command line
    INTERRUPTED = 130  # stopped by Ctrl-C: what a shell says of a command its SIGINT ended


class Refused(ValueError):
    """What RTB will not do as asked, said before anything ran: a wrong argument, an image or a case that isn't there,
    a solver with no command. The command line says it in a line (or as JSON with `--json` / `RTB_JSON=1`) and ends
    `Exit.NO_VERDICT`."""

    def __init__(self, message: str, *, code: str = "refused", choices: Sequence[str] | None = None):
        super().__init__(message)
        self.code = code
        self.choices = list(choices) if choices is not None else None

    def as_dict(self) -> dict:
        return {"ok": False, "code": self.code, "error": str(self),
                **({"choices": self.choices} if self.choices is not None else {})}


def refusal_payload(error: BaseException) -> dict:
    """Structured JSON refusal payload for CLI `--json` or `RTB_JSON=1`."""
    if isinstance(error, Refused):
        return error.as_dict()
    code = "not_found" if isinstance(error, FileNotFoundError) else "refused"
    return {"ok": False, "code": code, "error": said(error)}


def said(error: BaseException) -> str:
    """The error in one line: its text, or of what pydantic refused (a bench file, a case) each field, what it
    allows and what it was given."""
    from pydantic import ValidationError

    if not isinstance(error, ValidationError):
        return " ".join(str(error).split()) or type(error).__name__
    faults = [_fault(fault) for fault in error.errors(include_url=False)]
    more = [f"and {len(faults) - MOST_SAID} more"] if len(faults) > MOST_SAID else []
    return "; ".join(faults[:MOST_SAID] + more)


def _fault(fault: dict) -> str:
    field = ".".join(map(str, fault["loc"]))
    given = fault["input"]
    match fault["type"]:
        case "extra_forbidden":
            why = "there is no such key"
        case "missing":
            why = "it must be given"
        case "value_error" | "assertion_error":  # one of RTB's own, which says what it was given where that helps
            why = said(fault["ctx"]["error"])
        case _:
            why = fault["msg"] + (f", not {given!r}" if isinstance(given, (str, int, float)) and len(repr(given)) < 80
                                  else "")
    return f"{field}: {why}" if field else why


@contextlib.contextmanager
def refusing():
    """Around what is worked out before anything runs: what goes wrong in here (a ValueError, OSError or RuntimeError,
    as of an argument, a file or an image) is a refusal, by its reason."""
    try:
        yield
    except Refused:
        raise
    except (ValueError, OSError, RuntimeError) as e:
        raise Refused(said(e)) from e
