"""What a solver asks of its side of an episode, as values.

The bridge parses a client's request once, here (`parse`), into one of the types below, each bounded, and hands on
nothing else of what the client sent: the side acts on these, the command log keeps them (rtb/core/recorder.py), a
replay sends them again and the pose log writes them as text. So what a client sends can't reach a file, the world's
thread or a replay but as the kind of request it was. Whatever can't be one is refused (`Refused`) as a frame that
isn't JSON is: nothing of it is kept, and no robot refused it. `Command`, `Report` and `Close` are what a run is replayed
from (`Item`).

**The bounds.** A request is at most 64 KB (rtb/core/bridge.py's MAX_REQUEST_BYTES). Within it a command is an object
nested at most MAX_DEPTH deep, its names and strings at most MAX_TEXT characters and its numbers finite. Every command a
kit's sheet lists is an object of plain values, one deep; `follow_path`, RTB's own verb, whose points are lists or
objects of two or three numbers, is three. Of the 38,166 commands in the 1,414 logs kept on this machine (30 November
2026; agents' over the bridge and the kits' pilots'), the largest was 6 values and 161 bytes, one deep, and the longest
string 28 characters. An answer is a string of at most MAX_TEXT characters; the longest a shipped case takes is 14.

Before, the raw value went on. A value nested 2,000 deep (4 KB) parsed, was refused and logged, and then no result.json
could be written (`json.dumps` with an indent stops at about 1,000). Six nested 9,000 deep cost the world's thread 80 ms
(lists) to 152 ms (round a long string) on a Spark's slower cores and 43 to 66 ms on its faster ones, to write as text
in one line of poses.jsonl, where 75 ms of lag voids a sealed run on the real-time host (30 November 2026). And a refused
command that read `{"close": 0}` replayed as the close of a task."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from .usage import Usage

MAX_DEPTH = 3  # a command, its list of points, and a point
MAX_TEXT = 200  # characters of a name or a string in a command, and of an answer


class Refused(ValueError):
    """A client's message is no request: why, as the reply's `reason`."""


@dataclass(frozen=True)
class Hello:
    """The client's harness has started."""


@dataclass(frozen=True)
class Observe:
    image: bool  # with the camera's pictures


@dataclass(frozen=True)
class Status:
    pass


@dataclass(frozen=True)
class AskTask:
    """Which task is given now."""


@dataclass(frozen=True)
class Radio:
    text: str | None


@dataclass(frozen=True)
class Spent:
    """What the client spent so far (the `usage` op)."""

    usage: Usage


SIGNAL_KINDS = ("rate_limit", "overloaded", "quota_exhausted", "auth_error", "transient_network", "turn_healthy")
SIGNAL_FIELDS = frozenset({"op", "kind", "retry_after_s", "provider", "detail", "fatal"})


@dataclass(frozen=True)
class Signal:
    """Advisory upstream telemetry from the solver (e.g. HTTP 429 + Retry-After from `ctrl` or a policy client)."""

    kind: str
    retry_after_s: float | None = None
    provider: str | None = None
    detail: str = ""
    fatal: bool = False


@dataclass(frozen=True)
class Command:
    """A command for the robot, which takes it or refuses it."""

    cmd: dict


@dataclass(frozen=True)
class Report:
    """The answer to the question the case asks (an Inspect case)."""

    answer: str


@dataclass(frozen=True)
class Close:
    """The solver is done: with `task`, its number from 1, and with no other; or, with none, with the one given now."""

    task: int | None = None


Item = Command | Report | Close  # what a run is replayed from, and the command log keeps
Request = Hello | Observe | Status | AskTask | Radio | Spent | Signal | Item


def _command(msg: dict) -> Command:
    cmd = msg.get("cmd", {})
    if not isinstance(cmd, dict):
        raise Refused(f"a command is a mapping with a 'verb', got {type(cmd).__name__}")
    if not isinstance(cmd.get("verb", ""), str):
        raise Refused(f"a command's verb is a string, got {type(cmd['verb']).__name__}")
    left: list[tuple[object, int]] = [(cmd, 1)]
    while left:  # no recursion: the value may be nested as deep as JSON's reader goes
        value, depth = left.pop()
        match value:
            case dict() | list() if depth > MAX_DEPTH:
                raise Refused(f"a command is nested at most {MAX_DEPTH} deep")
            case dict():
                left += [(x, depth) for x in value] + [(x, depth + 1) for x in value.values()]
            case list():
                left += [(x, depth + 1) for x in value]
            case str() if len(value) > MAX_TEXT:
                raise Refused(f"a command's names and strings are at most {MAX_TEXT} characters; one is {len(value)}")
            case int() | float() if not _finite(value):
                raise Refused("a command's numbers are finite")
    return Command(cmd)


def _finite(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:  # a whole number beyond any float
        return False


def _radio(msg: dict) -> Radio:
    text = msg.get("text")
    if set(msg) - {"op", "text"} or ("text" in msg and (not isinstance(text, str) or not 0 < len(text) <= MAX_TEXT)):
        raise Refused(f"radio takes only an optional message of 1 to {MAX_TEXT} characters")
    return Radio(text)


def _report(msg: dict) -> Report:
    answer = msg.get("answer")
    if not isinstance(answer, str):
        raise Refused(f"an answer is a string, got {type(answer).__name__}")
    if len(answer) > MAX_TEXT:
        raise Refused(f"an answer is at most {MAX_TEXT} characters; this one is {len(answer)}")
    return Report(answer)


def _usage(msg: dict) -> Spent:
    try:
        return Spent(Usage.reported({k: v for k, v in msg.items() if k != "op"}))
    except ValueError as err:
        raise Refused(str(err)) from None


def _signal(msg: dict) -> Signal:
    unknown = set(msg) - SIGNAL_FIELDS
    if unknown:
        raise Refused(f"unknown signal field(s) {sorted(unknown)}: allowed are {sorted(SIGNAL_FIELDS - {'op'})}")
    kind = msg.get("kind")
    if not isinstance(kind, str) or kind not in SIGNAL_KINDS:
        raise Refused(f"a signal's `kind` is one of {list(SIGNAL_KINDS)}, got {kind!r}")
    retry = msg.get("retry_after_s")
    if retry is not None:
        if isinstance(retry, bool) or not isinstance(retry, (int, float)) or not _finite(retry) or retry < 0:
            raise Refused("a signal's `retry_after_s` is a non-negative finite number")
        retry = float(retry)
    provider = msg.get("provider")
    if provider is not None:
        if not isinstance(provider, str) or len(provider) > 64:
            raise Refused("a signal's `provider` is a string of at most 64 characters")
    detail = msg.get("detail", "")
    if not isinstance(detail, str) or len(detail) > MAX_TEXT:
        raise Refused(f"a signal's `detail` is a string of at most {MAX_TEXT} characters")
    fatal = bool(msg.get("fatal", kind in ("quota_exhausted", "auth_error")))
    return Signal(kind=kind, retry_after_s=retry, provider=provider, detail=detail, fatal=fatal)


def _close(msg: dict) -> Close:
    task = msg.get("task")
    if task is not None and (not isinstance(task, int) or isinstance(task, bool) or task < 1):
        raise Refused("a close's `task` is the number of the task given, from 1")
    return Close(task)


# every op a client may ask, and how its message is read
_READ: dict[str, Callable[[dict], Request]] = {
    "hello": lambda msg: Hello(), "observe": lambda msg: Observe(bool(msg.get("image", True))), "command": _command,
    "status": lambda msg: Status(), "report": _report, "usage": _usage, "signal": _signal, "close": _close,
    "task": lambda msg: AskTask(), "radio": _radio}
OPS = tuple(_READ)


def parse(msg: dict, ops: tuple[str, ...] = OPS) -> Request:
    """A client's message, a JSON object, as the request it is; `Refused` when it is none, or not one of `ops`, those
    served here."""
    op = msg.get("op")
    if op not in ops:
        if not isinstance(op, str):
            raise Refused(f"a request's `op` is one of {list(ops)}, got {type(op).__name__}")
        why = (f"{op!r} is not served here: the robot is driven through its own interface" if op in OPS
               else f"unknown op {op[:MAX_TEXT]!r}")
        raise Refused(f"{why}; ops are {list(ops)}")
    return _READ[op](msg)
