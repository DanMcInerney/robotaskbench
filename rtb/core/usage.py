"""What a solver spent on an episode: the `cost` block of every result, the same whatever the solver is.

A field is `None` when nobody measured it and 0 when it is known to be zero. `source` says who said so:
- `none`: nobody; RTB's own scripted agents are known zeros, a solver that reported nothing is unknown;
- `reported`: the solver's own usage, via the channel or bridge, or a final receipt (rtb/box/solver.py);
- `not_started`: a trial whose solver was never launched (its setup failed: rtb/trial/play.py), known zeros.

`tokens_in` counts every input token, `tokens_cached_in` the part of them served from the provider's cache.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

SOURCES = ("reported", "not_started", "none")
COUNTS = ("tokens_in", "tokens_out", "tokens_cached_in", "turns", "tool_calls")
# no figure a client reports is more: up to here every JSON reader has a whole number exact, and sums are finite
MOST = 2**53


@dataclass(frozen=True)
class Usage:
    tokens_in: int | None = None
    tokens_out: int | None = None
    tokens_cached_in: int | None = None
    usd: float | None = None
    turns: int | None = None  # the model's calls (a harness's turns)
    tool_calls: int | None = None
    source: str = "none"

    @classmethod
    def scripted(cls) -> Usage:
        """RTB's own scripted agents spend nothing: known zeros, not unknown."""
        return cls(0, 0, 0, 0.0, 0, 0)

    @classmethod
    def not_started(cls) -> Usage:
        """A live episode whose agent was never launched spent nothing: known zeros, and a budget charges them."""
        return cls(0, 0, 0, 0.0, 0, 0, source="not_started")

    @classmethod
    def reported(cls, fields: dict) -> Usage:
        """A client's `usage` op: the counts and `usd`, each a number from 0 to MOST, or null. Raises ValueError."""
        if not isinstance(fields, dict):
            raise ValueError(f"usage is an object, not {type(fields).__name__}")
        extra = sorted(set(fields) - {*COUNTS, "usd"})
        if extra:
            raise ValueError(f"usage takes {[*COUNTS, 'usd']}, not {extra}")
        for key, value in fields.items():
            ok = isinstance(value, int) if key in COUNTS else isinstance(value, (int, float))
            if value is not None and (not ok or isinstance(value, bool) or not 0 <= value <= MOST):  # nor not a number
                raise ValueError(f"usage {key} is a non-negative {'integer' if key in COUNTS else 'finite number'} up to "
                                 "2**53, or null")
        return cls(**fields, source="reported")

    def block(self) -> dict:
        return asdict(self)
