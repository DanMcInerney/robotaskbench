"""A trial's life: one value, one mover, one table of moves.

| State | What is true | Moves to |
| --- | --- | --- |
| `Admitted` | the keeper holds room for it; nothing runs | `Booting`, `Gone` |
| `Booting(n)` | its containers start, the world builds, each robot boots; boxes are set beside it | `Held`, `Running`, `Booting(n+1)` once, `Gone` |
| `Held` | every robot is up and every box set; the clock has not started | `Running`, `Gone` |
| `Running(k)` | the clock runs; task `k` is given | `Running(k+1)`, `Settling`, `Judged`, `Gone` |
| `Settling` | every link is cut; the last task is judged as the robot stands | `Judged`, `Gone` |
| `Judged` | the result and the gate's verdict are in | `Gone` |
| `Gone` | the record is whole, everything it started is removed, its room is free | none |

`Life.to` is the one mover: it holds every move to the table (`NEXT`), writes it into the trial's `events.jsonl`
(rtb/core/lifeline.py), and tells the machine's keeper the moves it places and measures by (rtb/keeper/keeper.py: the
boot's turn at `Booting`, the world's cores at `Running`). A boot that fails is tried once more with new containers,
which is `Booting(2)`, in this table and nowhere else (`BOOT_TRIES`).

Who makes which move:
- the trial's owner (rtb/trial/trial.py) makes them all but the tasks after the first: it learns `Running(1)` at the
  world's ready line on the real-time host, where the clock starts there, and makes it itself elsewhere (the first
  word to a world whose clock waits for one), then `Judged` as it has the result, and `Gone` as it leaves;
- the world writes each later task as it gives it, `Running(k)`, and `Settling` as the last part ends, into the same
  file with the world's own time (rtb/core/bridge.py), which the owner never waits on.

A robot on the real-time host boots with its boxes being set beside it, and its world's ready line is where its
clock starts: its trial goes from `Booting` to `Running` with no `Held` between. A world whose clock waits for a first
word is `Held` from its ready line until the owner gives that word.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..core import lifeline
from ..hosts.realtime.boots import BOOT_TRIES  # boots of a trial at the most: the second is the one more
from ..moves import no_move, refused

BY = "trial"  # who these moves are written by (rtb/core/lifeline.py)


@dataclass(frozen=True)
class Made:
    """Not yet a trial of the machine's: it has asked for no room."""


@dataclass(frozen=True)
class Admitted:
    pass


@dataclass(frozen=True)
class Booting:
    n: int = 1


@dataclass(frozen=True)
class Held:
    pass


@dataclass(frozen=True)
class Running:
    k: int = 1


@dataclass(frozen=True)
class Settling:
    pass


@dataclass(frozen=True)
class Judged:
    result: dict  # the result its owner returned


@dataclass(frozen=True)
class Gone:
    pass


State = Made | Admitted | Booting | Held | Running | Settling | Judged | Gone
NEXT: dict[type, frozenset[type]] = {
    Made: frozenset({Admitted, Gone}),
    Admitted: frozenset({Booting, Gone}),
    Booting: frozenset({Held, Running, Booting, Gone}),
    Held: frozenset({Running, Gone}),
    Running: frozenset({Running, Settling, Judged, Gone}),
    Settling: frozenset({Judged, Gone}),
    Judged: frozenset({Gone}),
    Gone: frozenset(),
}
OPEN = (Held, Running, Settling)  # the states in which its boxes may be used and its result asked for


class Life:
    """One trial's life (the module's text): `state`, moved by `to` alone. `folder` is the trial's, where each move is
    written (one that never had room has only its `gone`)."""

    def __init__(self, folder: Path, whose: str = "the trial"):
        self.folder, self.whose = Path(folder), whose
        self.state: State = Made()

    def to(self, new: State, **said) -> None:
        """The one move: refused where the table has none (a second `Booting` must be the next boot, and there is
        one more at the most; a `Running` the next task); written to the trial's events with what goes with it
        (`said`)."""
        old = self.state
        allowed = type(new) in NEXT[type(old)]
        if allowed and isinstance(old, Booting) and isinstance(new, Booting):
            allowed = new.n == old.n + 1 and new.n <= BOOT_TRIES
        if allowed and isinstance(old, Running) and isinstance(new, Running):
            allowed = new.k == old.k + 1
        if not allowed:
            raise no_move(f"{self.whose} in {self.folder}", old, new)
        self.state = new
        more = {"n": new.n} if isinstance(new, Booting) else {"k": new.k} if isinstance(new, Running) else {}
        lifeline.append(self.folder, BY, type(new).__name__.lower(), **more, **said)

    def require(self, called: str, *states: type) -> None:
        """A public call made in one of `states`, or refused by name."""
        if not isinstance(self.state, states):
            raise refused(self.whose, called, self.state)

    @property
    def open(self) -> bool:
        return isinstance(self.state, OPEN)

    @property
    def gone(self) -> bool:
        return isinstance(self.state, Gone)
