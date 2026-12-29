"""How `rtb` ends: its exit codes (`Exit`) and its refusals (`Refused`). It imports nothing of RTB's, so anything can
raise a refusal.

`PASSED` and `FAILED` are for what was judged. Whatever kept a command from judging ends `NO_VERDICT`, so that a CI job
never reads RTB's fault as the robot's:

| command | 0 | 1 | 2 |
|---|---|---|---|
| `run` | the pass mark was met (a file of matches alone: every match was judged) | it wasn't | trials not judged could turn it, or nothing was judged |
| `check` | the file is sound; with `--play`, the house did every lone trial and every match was judged | with `--play`, the house did not do one, or one was no task | it isn't sound; with `--play`, a trial was not judged |
| `up` | the trial came up and ended, and its record counts | never | it did not come up, or its record does not count |
| `play` | its input ended, and with it every trial | never | |
| `doctor`, `setup` | this machine has what was asked about | it lacks something | |
| `watch` | written | never | the folder lacks what it's made from |
| `robots`, `worlds`, `tasks`, `schema` | listed | never | |
| `dev play` | it succeeded (a match: a side won) | it didn't | every try was void, or the pair is N/A |
| `dev gates` | every gate held | one didn't | a run's every try was void, or the pair is N/A |
| `dev replay` | nothing differs | something does | |
| `dev validate` | every row holds | one got worse | recordings to measure aren't fetched |
| `dev chance` | every pair has its runs | never | a pair is short of runs: a sweep judges nothing |
| `dev pace` | every shipped pace is in what is required | one isn't | |
| `dev test` | every part passed | one failed | |
| `dev export` | written | never | the folder lacks what it's made from |
| `dev baseline` | recorded | never | a pair wasn't: recording judges no run |

In every row, 2 is also a refusal, a wrong command line or an error of RTB's own. Ctrl-C ends any command `INTERRUPTED`,
once its runs have ended. The world's own process (`python -m rtb.trial`) ends as rtb/trial/world.py says.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import traceback
from collections.abc import Iterator, Sequence
from enum import IntEnum

MOST_SAID = 5  # of a bad document's faults


class Exit(IntEnum):
    PASSED = 0
    FAILED = 1
    NO_VERDICT = 2  # argparse's own code for a wrong command line, too
    INTERRUPTED = 130  # what a shell says of a command that SIGINT ended


class Refused(ValueError):
    """What RTB will not do as asked, said in one line before anything runs."""

    def __init__(self, message: str, *, code: str = "refused", choices: Sequence[str] | None = None):
        super().__init__(message)
        self.code = code
        self.choices = list(choices) if choices is not None else None

    def as_dict(self) -> dict:
        return {"ok": False, "code": self.code, "error": str(self),
                **({"choices": self.choices} if self.choices is not None else {})}


@contextlib.contextmanager
def labelled(label: str) -> Iterator[None]:
    """A refusal raised inside says first what it is about."""
    try:
        yield
    except ValueError as e:
        raise ValueError(f"{label}: {e}") from None


def refusal_payload(error: BaseException) -> dict:
    if isinstance(error, Refused):
        return error.as_dict()
    code = "not_found" if isinstance(error, FileNotFoundError) else "refused"
    return {"ok": False, "code": code, "error": said(error)}


def said(error: BaseException) -> str:
    """The error in one line; of what pydantic refused, each field, what it allows and what it was given."""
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
        case "value_error" | "assertion_error":  # RTB's own
            why = said(fault["ctx"]["error"])
        case _:
            why = fault["msg"] + (f", not {given!r}" if isinstance(given, (str, int, float)) and len(repr(given)) < 80
                                  else "")
    return f"{field}: {why}" if field else why


@contextlib.contextmanager
def refusing():
    """Around what is worked out before anything runs: what goes wrong in here is a refusal."""
    try:
        yield
    except Refused:
        raise
    except (ValueError, OSError, RuntimeError) as e:
        raise Refused(said(e)) from e


# What the command line says in one line; any other error prints its traceback.
REFUSALS = (ValueError, OSError, RuntimeError)
JSON_ENV = "RTB_JSON"  # =1: a refusal is one JSON line on stderr
DEBUG = "RTB_DEBUG"  # =1: a refusal prints its traceback


def want_json(argv: list[str] | None) -> bool:
    if os.environ.get(JSON_ENV) == "1":
        return True
    words = sys.argv[1:] if argv is None else argv
    return "--json" in words


def guarded(command, argv: list[str] | None = None) -> int:
    """`command(argv)`'s exit code, whatever it raises; never Python's own 1, which would say that what was judged
    failed. How a world ended is read by type (rtb/core/ending.py), never from the line this prints."""
    if hasattr(sys.stdout, "reconfigure"):  # escape what the terminal can't show
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        return command(argv)
    except KeyboardInterrupt:  # what it ran has ended and cleaned up
        print("rtb: stopped by Ctrl-C", file=sys.stderr)
        return Exit.INTERRUPTED
    except Exception as e:
        if not isinstance(e, REFUSALS) or os.environ.get(DEBUG) == "1":
            traceback.print_exc()
        elif want_json(argv):
            print(json.dumps(refusal_payload(e)), file=sys.stderr)
        else:
            where = "" if isinstance(e, Refused) else f" ({DEBUG}=1 says where)"
            print(f"rtb: {said(e)}{where}", file=sys.stderr)
        return Exit.NO_VERDICT
