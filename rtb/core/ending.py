"""How a world starts and ends, told by type in its trial's folder and never by the text it prints. Every function is
given that folder. Either side can import this anywhere: it needs no Linux, MuJoCo or Docker.

The world writes `ready.json` once it serves, and `ended.json` before it exits (`telling`). Only a world that isn't
ready yet can have failed to boot, been refused or found the machine unready; any error after that is a crash. The host
reads them only once it has seen the world stop (`Stopped.of`): one that ends between two looks would seem to have said
nothing.
"""

from __future__ import annotations

import json
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from ..exits import REFUSALS
from ..hosts.room import BootFailed, MachineUnready, WorldGone, WorldKilled
from ..record import world

READY, ENDED = "ready.json", "ended.json"  # in the trial's world/
RESULT = "result.json"  # the world's result, in the same folder
TRACEBACK_CHARS = 4000  # an error's last lines
TRIES = 25  # 20 ms apart: Windows can't replace a file that a reader has open


# ---------------------------------------------------------------- how a world ended, as it tells it


@dataclass(frozen=True)
class WorldServed:
    """It served its episode to the end, or until its owner stopped it. Its result is in result.json."""


@dataclass(frozen=True)
class WorldBootFailed:
    """Its robot, or one of a match's two, didn't boot."""

    why: str


@dataclass(frozen=True)
class WorldUnready:
    """The machine couldn't start it. `failure` names the void."""

    failure: str
    why: str


@dataclass(frozen=True)
class WorldRefused:
    """One of REFUSALS, before it was ready. Its traceback is kept, since an error of RTB's own can be one of them."""

    type: str
    why: str
    traceback: str


@dataclass(frozen=True)
class WorldCrashed:
    """Any other error. Never a void by itself, since a solver may have caused it."""

    type: str
    why: str
    traceback: str


Ending = WorldServed | WorldBootFailed | WorldUnready | WorldRefused | WorldCrashed
ENDINGS: dict[str, type] = {kind.__name__: kind for kind in (WorldServed, WorldBootFailed, WorldUnready, WorldRefused,
                                                             WorldCrashed)}


def tell(folder: Path, ending: Ending) -> None:
    """Write `ending`, unless one is there: the first told is the run's. It never raises, so that a world whose folder
    can't be written still raises its own error."""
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
    path = world(folder) / ENDED
    try:
        said = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(said, dict) or said.get("ending") not in ENDINGS:
        raise ValueError(f"{path} holds no recognized ending")
    return ENDINGS[said.pop("ending")](**said)


def clear(folder: Path) -> None:
    """Remove what another run left in the folder: it would be taken for this run's."""
    for name in (READY, ENDED, RESULT):
        (world(folder) / name).unlink(missing_ok=True)


def _json(body: dict) -> bytes:
    return (json.dumps(body, indent=2) + "\n").encode("utf-8")


# ---------------------------------------------------------------- the world's side


def ending_of(error: MachineUnready) -> Ending:
    return WorldBootFailed(str(error)) if isinstance(error, BootFailed) else WorldUnready(error.failure, str(error))


class Telling:
    """A world's word of itself, in its folder."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.serves = False

    def ready(self, line: dict) -> None:
        """It serves, with this ready line. It raises when that can't be written, since the host waits for it."""
        from .cachefile import replace

        self.serves = True
        path = world(self.folder) / READY
        path.parent.mkdir(parents=True, exist_ok=True)
        if not replace(path, (json.dumps(line) + "\n").encode("utf-8"), TRIES):
            raise OSError(f"the world's ready line could not be written to {path}")

    def ended_by(self, error: BaseException) -> Ending:
        if not self.serves and isinstance(error, MachineUnready):
            return ending_of(error)
        kind = WorldRefused if not self.serves and isinstance(error, REFUSALS) else WorldCrashed
        return kind(type(error).__name__, str(error), "".join(traceback.format_exception(error))[-TRACEBACK_CHARS:])


@contextmanager
def telling(folder: Path) -> Iterator[Telling]:
    """Serve a world inside this: however it ends the folder is told, before anything outside hides the error's type."""
    clear(folder)
    world = Telling(folder)
    try:
        yield world
    except BaseException as error:
        tell(folder, world.ended_by(error))
        raise
    tell(folder, WorldServed())


# ---------------------------------------------------------------- the host's side


@dataclass(frozen=True)
class Running:
    """`oom_killed`: the kernel has killed a process of it for memory."""

    oom_killed: bool = False


@dataclass(frozen=True)
class Stopped:
    """A world that its host has seen stop. `exit_code` is None when its container is gone."""

    exit_code: int | None
    oom_killed: bool
    told: Ending | None

    @classmethod
    def of(cls, folder: Path, exit_code: int | None, oom_killed: bool = False) -> Stopped:
        """Reads what it told, so only for a world that has stopped."""
        return cls(exit_code, oom_killed, read(folder))

    @property
    def gone(self) -> bool:
        return self.exit_code is None

    def start_error(self, log: str) -> RuntimeError:
        """Why it stopped before any solver saw it: a failed boot, the machine's fault, or else a start that would only
        fail again, with the end of its `log`."""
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
        """As the trial's result.json keeps it (`world_ended`)."""
        told = None if self.told is None else {"ending": type(self.told).__name__, **asdict(self.told)}
        return {"exit_code": self.exit_code, "oom_killed": self.oom_killed, "told": told}


def killed_why(before: str) -> str:
    return (f"the kernel's out-of-memory killer ended the world's container, or a process in it, before {before}: the "
            "machine's memory, or the world's own limit, ran out, never the solver's doing, so run it again with fewer "
            "stacks at once or more memory free")


def gone_why(before: str) -> str:
    return (f"the world's container was removed before {before}, by the machine's keeper or by hand: never the "
            "solver's doing, which reaches no Docker, so run it again")
