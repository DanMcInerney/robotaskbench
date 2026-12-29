"""What a solver spent: the `cost` of every result. A field is None when nobody measured it, and 0 when it is known to
be zero. `tokens_in` counts all input tokens, `tokens_cached_in` those of them from the provider's cache."""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Literal

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

STRICT = ConfigDict(strict=True, extra="forbid")
Count = Annotated[int, Field(ge=0, le=2**53)]  # up to here every JSON reader has a whole number exact
Amount = Annotated[float, Field(ge=0, le=2**53, allow_inf_nan=False)]


@dataclass(frozen=True, config=STRICT)
class Spent:
    tokens_in: Count | None = None
    tokens_out: Count | None = None
    tokens_cached_in: Count | None = None
    usd: Amount | None = None
    turns: Count | None = None  # the model's calls
    tool_calls: Count | None = None


@dataclass(frozen=True, config=STRICT)
class Usage(Spent):
    source: Literal["reported", "not_started", "none"] = "none"  # its own word; its solver never started; nobody's

    @classmethod
    def scripted(cls) -> Usage:
        """RTB's own scripted agents: known zeros."""
        return cls(0, 0, 0, 0.0, 0, 0)

    @classmethod
    def not_started(cls) -> Usage:
        """A trial whose solver never started: known zeros."""
        return cls(0, 0, 0, 0.0, 0, 0, source="not_started")

    @classmethod
    def reported(cls, fields: dict) -> Usage:
        return cls(**asdict(Spent(**fields)), source="reported")

    def block(self) -> dict:
        return asdict(self)
