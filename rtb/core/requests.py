"""What a solver may ask on its task channel, each read once into a bounded value. The bounds are for the world's
thread, which writes what it takes: a very long value would make the world lag, and that voids the run."""

from __future__ import annotations

from dataclasses import fields
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, TypeAdapter, ValidationError
from pydantic.dataclasses import dataclass

from . import usage
from .untrusted import clean
from .usage import STRICT, Amount

MAX_TEXT = 200  # characters of an answer and of a message
Text = Annotated[str, Field(max_length=MAX_TEXT), AfterValidator(clean)]


@dataclass(frozen=True, config=STRICT)
class Start:
    """The clock starts: the first word, from the trial's owner."""

    op: Literal["start"] = "start"


@dataclass(frozen=True, config=STRICT)
class Status:
    op: Literal["status"] = "status"


@dataclass(frozen=True, config=STRICT)
class AskTask:
    op: Literal["task"] = "task"


@dataclass(frozen=True, config=STRICT)
class Report:
    """The answer to the question that the case asks."""

    answer: Text
    op: Literal["report"] = "report"


@dataclass(frozen=True, config=STRICT)
class Close:
    """The solver is done with `task`, its number from 1; with none, with the one given now."""

    task: Annotated[int, Field(ge=1)] | None = None
    op: Literal["close"] = "close"


@dataclass(frozen=True, config=STRICT)
class Radio:
    """A message to the other robots; with no text, read theirs."""

    text: Annotated[Text, Field(min_length=1)] | None = None
    op: Literal["radio"] = "radio"


@dataclass(frozen=True, config=STRICT)
class Spent(usage.Spent):
    """What the solver has spent so far."""

    op: Literal["usage"] = "usage"

    def usage(self) -> usage.Usage:
        return usage.Usage(*(getattr(self, field.name) for field in fields(usage.Spent)), source="reported")


@dataclass(frozen=True, config=STRICT)
class Signal:
    """What the solver's side says of its model's provider. Only advice."""

    kind: Literal["rate_limit", "overloaded", "quota_exhausted", "auth_error", "transient_network"]
    retry_after_s: Amount | None = None
    provider: Text | None = None
    detail: Text = ""
    fatal: bool | None = None
    op: Literal["signal"] = "signal"


@dataclass(frozen=True)
class Command:
    """A command for the robot, from RTB's own agents: a solver uses its robot's interface."""

    cmd: dict


Item = Command | Report | Close  # what the command log keeps, and a replay sends
Request = Start | Status | AskTask | Report | Close | Radio | Spent | Signal
_REQUEST = TypeAdapter(Annotated[Request, Field(discriminator="op")])


def parse(line: bytes) -> Request:
    """A line of a client's as its request, or ValueError with why it is none."""
    try:
        return _REQUEST.validate_json(line)
    except ValidationError as e:
        raise ValueError("; ".join(": ".join((*map(str, wrong["loc"][1:]), wrong["msg"])) for wrong in e.errors())) from None
