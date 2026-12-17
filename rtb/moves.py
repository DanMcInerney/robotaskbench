"""The one wording of a state machine's refusals, which every mover in RTB raises (each its own `_to` and table): a move
its table doesn't hold, `no_move(owner, old, new)`, "{owner}: no move from {old} to {new}"; and a public call out of
its turn, `refused(owner, call, state)`, "{owner}.{call}: refused while {state}". A state is named one way (`named`):
an Enum member by its name, a state that is a class (a frozen dataclass, a type in a table) by the class's name. It
imports nothing, so a devices process or a firmware's model can raise it."""

from __future__ import annotations

from enum import Enum


def named(state) -> str:
    """A state as a refusal names it: an Enum member by its name, any other by its class's name (or itself, a class)."""
    if isinstance(state, Enum):
        return state.name
    return state.__name__ if isinstance(state, type) else type(state).__name__


def no_move(owner: str, old, new) -> RuntimeError:
    """The refusal of a move from `old` to `new` that `owner`'s table doesn't hold."""
    return RuntimeError(f"{owner}: no move from {named(old)} to {named(new)}")


def refused(owner: str, call: str, state) -> RuntimeError:
    """The refusal of `owner`'s public `call` out of its turn, in `state`."""
    return RuntimeError(f"{owner}.{call}: refused while {named(state)}")
