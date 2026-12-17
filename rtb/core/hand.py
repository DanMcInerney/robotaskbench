"""What a composed chain leaves in its robot's hand, task by task, on the floor and at a station alike.

A block says what its task does with the hand (`Use`, `blocks.Block.hand`), and `after` moves the hand by `_NEXT`, which
holds every move there is. A chain that asks for any other (a second thing into a full hand, or a Carry of one thing with
another in it) is refused by name, before anything is built: no robot of RTB's has a hand for two.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class Use(Enum):
    """What a task does with the hand."""

    KEEPS = auto()  # nothing: a Go, a Find
    TAKES = auto()  # a Pickup: takes its thing and ends holding it
    PUTS = auto()  # a Carry, a Place: ends with its thing put down, picked up first unless the hand holds it


@dataclass(frozen=True)
class Empty:
    """The hand holds nothing: at the start, and once its thing is put down."""


@dataclass(frozen=True)
class Holding:
    """The hand holds `thing`, which a Pickup took."""

    thing: str


Hand = Empty | Holding
_NEXT: dict[type, dict[Use, type]] = {
    Empty: {Use.KEEPS: Empty, Use.TAKES: Holding, Use.PUTS: Empty},
    Holding: {Use.KEEPS: Holding, Use.PUTS: Empty},  # puts down the thing held, and no other
}


def after(hand: Hand, use: Use, thing: str | None, otherwise: str) -> Hand:
    """The hand after a task that uses it so, on `thing`. A ValueError for a move `_NEXT` does not hold says what the
    hand holds, and `otherwise`: what to do instead, `{held}` in it being that thing."""
    new = _NEXT[type(hand)].get(use)
    if isinstance(hand, Holding) and (new is None or (use is Use.PUTS and thing != hand.thing)):
        raise ValueError(f"the hand holds {hand.thing}, and takes one thing at a time: {otherwise.format(held=hand.thing)}")
    return hand if use is Use.KEEPS else Holding(thing) if new is Holding else Empty()
