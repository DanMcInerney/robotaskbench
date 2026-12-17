"""Which of a recording's waiting runs starts next (rtb/testing/recording.py, `rtb dev baseline`), and whether the
machine's keeper has room for it now (rtb/keeper/client.py). It holds nothing, and what it says is true of now only.

Each run has a `Need`: its trial's ask of the keeper (`stack`), or none for a run in this machine's own process. One
choice (`starts`) puts all it asks to one look at what the keeper holds (`one_look`), worked out aside from the
recording's thread (phases.py's `aside`): a look takes a moment. `choose` goes by the waiting runs' order:

1. With none running the first starts, unasked: where the machine is full it waits at the keeper's door, and one the
   machine could never hold is refused there by name. So a recording always goes on.
2. Otherwise the first starts as soon as the keeper has room for it.
3. Until then a later one starts where the keeper has room for it and would still have room for the first: whatever
   the first waits for, later ones leave it. So the first always starts in the end, and then the next is the first.

**Its own runs are counted once.** The keeper sees a run's trial once the run asks for its room, so each run says whose
it is as it asks (`asking_for`), which the keeper tells back of every trial it holds (its `status`), and the runs a look
finds among none of them yet are counted `beside` those it does.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache

from ..core.ending import MachineUnready
from ..keeper import client as keeper


@dataclass(frozen=True)
class Need:
    """What a run takes of the machine while it runs: `stack`, what its trial asks of the keeper, or None for a run
    in this process. Two alike are one kind, asked about once."""

    stack: Hashable | None = None


def choose(waiting: Sequence[Need], running: Sequence[Need], at_once: int,
           room: Callable[[Need, tuple[Need, ...]], bool]) -> int | None:
    """Which of `waiting`, in order, starts now beside `running` (the module's text), or None. At most `at_once` run
    together; `room(need, kept)` is whether the keeper has room now for `need`'s trial with room kept for `kept`'s."""
    if not waiting or (running and len(running) >= at_once):
        return None
    if not running:
        return 0
    first, refused = waiting[0], set()
    for i, need in enumerate(waiting):
        kept = (first,) if i else ()
        if need in refused:
            continue
        if need.stack is None or room(need, tuple(k for k in kept if k.stack is not None)):
            return i
        refused.add(need)
    return None


def starts(waiting: Sequence[Need], running: Mapping[str, Need], at_once: int,
           aside: Callable[[object, Callable[[], int | None]], int | None] = lambda about, work: work()) -> int | None:
    """Which of `waiting` starts now beside the runs under way (`running`, by what each is `asking_for`), or None
    (`choose`), by one look at the machine. Where the keeper must be asked, `aside(about, work)` says it: `work`'s
    answer, or None until it has one (phases.py's `aside`)."""
    waiting, running = list(waiting), dict(running)
    asked = False

    def ask(*_) -> bool:
        nonlocal asked
        asked = True
        return False

    found = choose(waiting, list(running.values()), at_once, ask)
    if not asked:
        return found

    def work() -> int | None:
        on = one_look()
        return choose(waiting, list(running.values()), at_once, lambda need, kept: fits(need, kept, running, on))

    return aside((waiting, running, at_once), work)


def one_look() -> Callable:
    """A look at what the machine's keeper holds (its `status`), taken once it is asked for, and the same one from
    then on."""
    return cache(keeper.status)


def fits(need: Need, kept: Iterable[Need], running: Mapping[str, Need], look: Callable | None = None) -> bool:
    """Whether the keeper has room now for `need`'s trial, with room kept for the trials of `kept`, beside every trial
    it holds or has been asked for and those of the runs under way (`running`) that haven't asked yet. One the machine
    could never hold has "room": it starts, and is refused by name."""
    try:
        on = (look or keeper.status)()
        asked = {trial.get("owner") for trial in on.get("trials") or ()}
        beside = [other.stack for word, other in running.items() if word not in asked and other.stack is not None]
        answer = keeper.holds(need.stack, beside=[*beside, *(other.stack for other in kept)], most=1)
        return bool(answer["count"]) or answer["never"] is not None
    except MachineUnready:
        return False


def asking_for(word: str):
    """For the block, in a run's own thread: its trial's ask says `word`."""
    return keeper.asking_for(word)
