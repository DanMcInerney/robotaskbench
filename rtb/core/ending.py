"""How a world starts and ends, told by type in its trial's folder (its record's `world/`, rtb/record) and never by the
text it prints. Every function here is given the trial's folder.

A world (`python -m rtb.trial`, rtb/trial/world.py, or a stack's world the lane runs: rtb/hosts/realtime/lane.py) runs in a process of
its own, most often in a container, and its host must know how it ended: a robot that didn't boot is booted again, a
machine that had no room is asked again, and any other failure is neither. Until 30 November 2026 the host looked for
the word `BootFailed` in what the world printed. From 29 November the command line said each error in a line without
its type, so no sealed robot's failed boot got its second try, and every test of it supplied the word itself. What a
world prints is for people now.

**The world's side** (`telling`): `ready.json` (READY), its ready line, once it serves; then `ended.json` (ENDED), one
of `ENDINGS`, before it exits. Each is put in place whole, so a reader finds all of one or none. The first ending told
is the run's (`tell`), so the boot's own edge (rtb/hosts/realtime/kit.py), which tells a failed boot whatever runs the
world, and the serving around it say one thing. A world's phase (`Telling`) is `Starting`, then `Ready`, then its ending:
only a world that isn't ready yet can have failed to boot, been refused or found the machine unready, and only a ready
one can have served. An error once it is ready is a crash, whatever its type.

**The host's side** (`Stopped.of`): the folder is read only once the world is seen to have stopped, since a world tells
its ending before it exits: read any sooner, a world that ends between the two looks has stopped without a word. The
host's own facts (its exit code, and whether the kernel killed a process of it for memory) are kept beside what it
told. A world with no ending was killed, or never came to `telling`.

**A folder used again** has another run's files in it, and a host reads `result.json` there for this run's. So `clear`
removes what another run told and its result before each boot, on the host's side and the world's (`telling` starts
with it): until 30 November 2026 a run in a used folder could be given the run before's verdict, and its world, seen
to have a result, was stopped as it started.

**A start the machine failed** (`MachineUnready`) is raised where it is known, on the host or in the world, and carries
the name of the void it is (`failure`): no solver has run, so the run is void, costs nothing, and a run plays it again
(rtb/trial/play.py's `NotStarted`). A new one is a subclass with its `failure`. What would fail every time (a case
that isn't one, an image that isn't there, a machine too small for the stack) is not one: it would only fail again.

It imports nothing of Linux, MuJoCo or Docker, so either side can read it anywhere, the devices process of a real-time
robot among them."""

from __future__ import annotations

import json
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from ..moves import no_move
from ..record import world

READY, ENDED = "ready.json", "ended.json"  # in the trial's world/
RESULT = "result.json"  # the world's result there (rtb/core/episode.py's `save`)
TRACEBACK_CHARS = 4000  # the end of an error's traceback, as ENDED keeps it
TRIES = 25  # of a file's being put in place, 20 ms apart: on Windows one a reader has open can't be replaced
# The errors the command line says in one line, exit code 2, as it says a wrong argument (rtb/__main__.py's `main`):
# from a world that isn't ready, a refusal.
REFUSALS = (ValueError, OSError, RuntimeError)


# ---------------------------------------------------------------- a start the machine failed


class MachineUnready(RuntimeError):
    """The machine couldn't start the run, and may be able to later (the module's text). `failure`, the subclass's or
    the one given, names the void. A wait for room here raises rtb/hosts/room.py's `NoRoom`."""

    failure: str

    def __init__(self, why: str, failure: str | None = None):
        super().__init__(why)
        if failure is not None:
            self.failure = failure

    def ending(self) -> Ending:
        """What a world that raises it tells."""
        return WorldUnready(self.failure, str(self))


class WorldKilled(MachineUnready):
    """The kernel killed a process of the world's container for memory before the world was ready."""

    failure = "memory_killed"


class WorldGone(MachineUnready):
    """The world's container was removed under its trial, before the world was ready or after (`Stopped.gone`):
    by the machine's keeper, or by hand. No solver reaches Docker, so it is the machine's, and run again."""

    failure = "world_gone"


class BootFailed(MachineUnready):
    """A real-time robot didn't boot: no solver has seen it, and it's tried once more with new containers (`boot_tries`,
    rtb/hosts/realtime/boots.py). Kits and callers import it from rtb/hosts/realtime."""

    failure = "boot_failed"

    def ending(self) -> Ending:
        return WorldBootFailed(str(self))


# ---------------------------------------------------------------- how a world ended, as it tells it


@dataclass(frozen=True)
class WorldServed:
    """It served its episode to the end, or until its owner stopped it (the result's `stopped_by`): its result is in
    result.json."""


@dataclass(frozen=True)
class WorldBootFailed:
    """Its robot, or one of a match's two, didn't boot (`BootFailed`)."""

    why: str


@dataclass(frozen=True)
class WorldUnready:
    """The machine couldn't start it (`MachineUnready`): `failure` names the void."""

    failure: str
    why: str


@dataclass(frozen=True)
class WorldRefused:
    """Before it was ready, one of REFUSALS: its `type`, what it said, and the end of its traceback, since an error of
    RTB's own can be one of them too."""

    type: str
    why: str
    traceback: str


@dataclass(frozen=True)
class WorldCrashed:
    """Any other error, and every error once it was ready. Never a void by itself, since a solver may have caused it."""

    type: str
    why: str
    traceback: str


Ending = WorldServed | WorldBootFailed | WorldUnready | WorldRefused | WorldCrashed
ENDINGS: dict[str, type] = {kind.__name__: kind for kind in (WorldServed, WorldBootFailed, WorldUnready, WorldRefused,
                                                             WorldCrashed)}


def tell(folder: Path, ending: Ending) -> None:
    """`ending` in `folder`'s ENDED, unless one was told already. It never raises, since a world whose folder can't be
    written must still raise its own error: that is said on stderr, and the host is left its own facts."""
    from .cachefile import replace

    path = world(folder) / ENDED
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        told = path.exists() or replace(path, _json({"ending": type(ending).__name__, **asdict(ending)}), TRIES)
    except OSError:
        told = False
    if not told:
        print(f"rtb: the world's ending could not be written to {path}: {ending}", file=sys.stderr, flush=True)


def read(folder: Path) -> Ending | None:
    """Read the ending or return None if absent. Malformed records raise."""
    path = world(folder) / ENDED
    try:
        said = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(said, dict) or said.get("ending") not in ENDINGS:
        raise ValueError(f"{path} holds no recognized ending")
    return ENDINGS[said.pop("ending")](**said)


def clear(folder: Path) -> None:
    """What another run told and its result, gone from `folder`: each would be taken for the next run's."""
    for name in (READY, ENDED, RESULT):
        (world(folder) / name).unlink(missing_ok=True)


def _json(body: dict) -> bytes:
    return (json.dumps(body, indent=2) + "\n").encode("utf-8")


# ---------------------------------------------------------------- the world's side


@dataclass(frozen=True)
class Starting:
    """Being built and booted: nothing serves yet."""


@dataclass(frozen=True)
class Ready:
    """It serves, as its ready line says."""

    line: dict


ENDINGS_TYPES = tuple(ENDINGS.values())

_NEXT: dict[type, frozenset[type]] = {
    Starting: frozenset({Ready, WorldBootFailed, WorldUnready, WorldRefused, WorldCrashed}),
    Ready: frozenset({WorldServed, WorldCrashed}),
    **{kind: frozenset() for kind in ENDINGS.values()},
}


class Telling:
    """One world's word of itself, in its run folder (the module's text): `ready` once, and its ending, by `telling`."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.phase: Starting | Ready | Ending = Starting()

    def _to(self, new: Starting | Ready | Ending) -> None:
        if type(new) not in _NEXT[type(self.phase)]:
            raise no_move(f"the world of {self.folder}", self.phase, new)
        self.phase = new

    def ready(self, line: dict) -> None:
        """It serves: `line` in READY, whole. One that can't be written raises, since the host would wait for it."""
        from .cachefile import replace

        self._to(Ready(line))
        path = world(self.folder) / READY
        path.parent.mkdir(parents=True, exist_ok=True)
        if not replace(path, (json.dumps(line) + "\n").encode("utf-8"), TRIES):
            raise OSError(f"the world's ready line could not be written to {path}")

    def end(self, error: BaseException | None = None) -> None:
        """It ended: served, or by `error`, which its type and the phase it came in tell (the module's text)."""
        ending = WorldServed() if error is None else self._of(error)
        self._to(ending)
        tell(self.folder, ending)

    def _of(self, error: BaseException) -> Ending:
        starting = isinstance(self.phase, Starting)
        if starting and isinstance(error, MachineUnready):
            return error.ending()
        kind = WorldRefused if starting and isinstance(error, REFUSALS) else WorldCrashed
        return kind(type(error).__name__, str(error), "".join(traceback.format_exception(error))[-TRACEBACK_CHARS:])


@contextmanager
def telling(folder: Path) -> Iterator[Telling]:
    """Serve a world inside it: the block says when the world is ready (`Telling.ready`), and however it ends, an
    interrupt among them, `folder` is told, before anything outside the block (the command line's one line of an error)
    hides its type. An error goes on."""
    clear(folder)
    world = Telling(folder)
    try:
        yield world
    except BaseException as error:
        if not isinstance(world.phase, ENDINGS_TYPES):
            world.end(error)
        raise
    if not isinstance(world.phase, ENDINGS_TYPES):
        world.end()


# ---------------------------------------------------------------- the host's side


@dataclass(frozen=True)
class Running:
    """A world that runs. `oom_killed`: the kernel has killed a process of it for memory."""

    oom_killed: bool = False


@dataclass(frozen=True)
class Stopped:
    """A world its host has seen stop, made by `of` alone: its exit code (a container's, or a process's own; None
    where its container is gone, and its code with it: `gone`), whether the kernel killed a process of it for memory,
    and what it told, None if nothing."""

    exit_code: int | None
    oom_killed: bool
    told: Ending | None

    @classmethod
    def of(cls, folder: Path, exit_code: int | None, oom_killed: bool = False) -> Stopped:
        """A world just seen to have stopped: what it told is read here, so never before (the module's text)."""
        return cls(exit_code, oom_killed, read(folder))

    @property
    def gone(self) -> bool:
        """Whether its container was removed under it (`WorldGone`), rather than seen to end."""
        return self.exit_code is None

    def start_error(self, log: str) -> RuntimeError:
        """Why it stopped before any solver saw it, as its host raises it: the failed boot it told, or what of the
        machine's it told or the host saw, else a failed start that would only fail again, with the end of its `log`
        for whoever reads it."""
        if isinstance(self.told, WorldBootFailed):
            return BootFailed(f"the robot didn't boot: {self.told.why}")
        if isinstance(self.told, WorldUnready):
            return MachineUnready(self.told.why, self.told.failure)
        if self.gone:
            return WorldGone(gone_why("it was ready"))
        if self.oom_killed:
            return WorldKilled(killed_why("it was ready"))
        return RuntimeError(f"the world stopped before a solver saw it: {self.said()}:\n{log[-2000:]}")

    def said(self) -> str:
        """In words, for a person."""
        match self.told:
            case WorldServed():
                how = "it served its episode to the end"
            case WorldBootFailed(why):
                how = f"its robot didn't boot: {why}"
            case WorldUnready(_, why):
                how = f"the machine couldn't start it: {why}"
            case WorldRefused(kind, why):
                how = f"it was refused: {kind}: {why}"
            case WorldCrashed(kind, why):
                how = f"it crashed: {kind}: {why}"
            case None:
                how = "it didn't say why"
        killed = ", a process of it killed by the kernel for memory" if self.oom_killed else ""
        code = "its container removed under it" if self.gone else f"exit code {self.exit_code}"
        return f"{how} ({code}{killed})"

    def block(self) -> dict:
        """As a trial's record keeps it (`world_ended` in its result.json), its traceback with it."""
        told = None if self.told is None else {"ending": type(self.told).__name__, **asdict(self.told)}
        return {"exit_code": self.exit_code, "oom_killed": self.oom_killed, "told": told}


def killed_why(before: str) -> str:
    """`memory_killed` of a world, in words: the kernel's kill came before `before` did."""
    return (f"the kernel's out-of-memory killer ended the world's container, or a process in it, before {before}: the "
            "machine's memory, or the world's own limit, ran out, never the solver's doing, so run it again with fewer "
            "stacks at once or more memory free")


def gone_why(before: str) -> str:
    """`world_gone`, in words: the world's container was removed before `before` came."""
    return (f"the world's container was removed before {before}, by the machine's keeper or by hand: never the "
            "solver's doing, which reaches no Docker, so run it again")
