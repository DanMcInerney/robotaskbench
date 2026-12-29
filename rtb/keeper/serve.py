"""The keeper's door: its socket, a thread for each connection, and each trial's line (wire.py) taken through its moves.

- **A trial whose line closes is removed:** its owner died, and nothing else would. Its folder of measurements goes then
  too, and not before, since its owner copies what it keeps and then closes.
- **A line taken up again replaces the one before,** which then removes nothing as it closes.
- **A failure of the keeper's own never removes a trial.** It is answered `refused`.
- **A trial found with no line,** left by a keeper that died, waits `ADOPT_S` for its owner, and is then removed."""

from __future__ import annotations

import shutil
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import room
from .keeper import Keeper, NoSuchTrial, State
from .room import Ask, Held, Limits, Share, Use
from .target import What
from .wire import SOCKET, TRIALS, Closed, Line, bind

ADOPT_S = 120.0
FIRST_S = 30.0


class Server:
    """The keeper's door. What touches Docker is given to it, so that a test gives its own."""

    def __init__(self, keeper: Keeper, folder: Path,
                 remove: Callable[[str, list[str] | None], tuple[list[str], list[str]]],
                 use_of: Callable[[str, dict | None], Use], disk: Callable[[str, dict[str, int], bool], dict],
                 say: Callable[[str], None] = lambda text: None, place: Callable[[], None] = lambda: None):
        self.keeper, self.folder, self.remove, self.use_of, self.disk = keeper, Path(folder), remove, use_of, disk
        self.say = say
        self.place = place  # puts each container where its part runs now
        self.lines = 0  # connections open now
        self.last = time.monotonic()
        self.adopted: dict[str, float] = {}  # trials found with no line, and when each one's wait ends
        self.line_of: dict[str, Line] = {}  # each trial's latest line
        self._count = threading.Lock()
        self._closing = threading.Event()
        self.sock = bind(self.folder / SOCKET)
        self.thread = threading.Thread(target=self._accept, name="rtb-keeper-door", daemon=True)
        self.thread.start()

    def close(self) -> None:
        """Take no more connections and end the door's thread. On Linux closing a socket doesn't wake its `accept`, so
        it is shut down first."""
        self._closing.set()
        try:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()
        finally:
            (self.folder / SOCKET).unlink(missing_ok=True)
        if self.thread is not threading.current_thread():
            self.thread.join(1.0)

    def close_if_idle(self, idle_s: float) -> bool:
        """Close if no connection was open and no trial held for `idle_s`. A connection that comes meanwhile is refused,
        and its asker starts the next keeper."""
        with self._count:
            if self.lines or self.keeper.trials or self.adopted:
                self.last = time.monotonic()
                return False
            if time.monotonic() - self.last < idle_s:
                return False
            self._closing.set()
        self.close()
        return True

    def adopt(self, trials: set[str], now: float | None = None) -> None:
        """Wait `ADOPT_S` for the owners of trials whose containers were found with no line."""
        now = time.monotonic() if now is None else now
        with self._count:
            for ident in trials:
                if ident not in self.keeper.trials:
                    self.adopted.setdefault(ident, now + ADOPT_S)

    def orphans(self, now: float | None = None) -> set[str]:
        now = time.monotonic() if now is None else now
        with self._count:
            late = {ident for ident, until in self.adopted.items() if now >= until}
            for ident in late:
                del self.adopted[ident]
        return late

    def waited_for(self) -> set[str]:
        with self._count:
            return set(self.adopted)

    def _accept(self) -> None:
        while not self._closing.is_set():
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with self._count:
                if self._closing.is_set():
                    conn.close()
                    return
                # Counted under this lock, so that `close_if_idle` can't end the keeper between
                self.lines += 1
            try:
                threading.Thread(target=self._serve, args=(Line(conn),), name="rtb-keeper-line",
                                 daemon=True).start()
            except RuntimeError as why:  # no thread to be had (the container's process limit)
                with self._count:
                    self.lines -= 1
                conn.close()
                self._log(f"a connection was refused: no thread for it ({why})")

    def _serve(self, line: Line) -> None:
        try:
            first = line.receive(FIRST_S)
            match first.get("op"):
                case "status":
                    line.send(self.keeper.status())
                case "frames":
                    self.keeper.frames(str(first["device"]), float(first["share"]))
                case "holds":
                    line.send({"holds": self._holds(first)})
                case "disk":
                    line.send({"disk": self.disk(str(first["id"]), first["caps"], first["exact"])})
                case "trial":
                    self._trial(line, first)
                case other:
                    line.send({"refused": f"a keeper is asked for status, frames, holds, a look at a trial's disk or a "
                                          f"trial's line, not {other!r}"})
        except (Closed, TimeoutError):
            pass
        except Exception as why:  # noqa: BLE001 (a line it can't read, or a failure of its own, is told to its asker)
            try:
                line.send({"refused": f"{type(why).__name__}: {why}"})
            except Closed:
                pass
        finally:
            with self._count:
                self.lines -= 1
                self.last = time.monotonic()
            line.close()

    def _ask(self, said: dict, beside: list[Held]) -> Ask:
        """The trial `said` describes, on the device that draws the least of those that may draw its cameras."""
        kind = str(said["kind"])
        devices = [str(device) for device in said.get("devices") or ()]
        solver = str(said.get("solver") or "") or None
        use = self.use_of(kind, said.get("use"))
        boxes = tuple(Share(**box) for box in said.get("boxes") or ())
        limits = Limits(**(said.get("limits") or {}))
        cores = float(said.get("cores") or 0.0)
        asks = [self.keeper.kinds.priced(Ask(kind, use, boxes, device, limits, cores, solver=solver))
                for device in devices or [None]]
        if len(asks) == 1:
            return asks[0]
        others = [held.ask for held in beside]
        return min(asks, key=lambda a: (bool(room.frame_wait(a, beside) or room.drawing(a, [*others, a])),
                                        sum(o.use.draw_s for o in others if o.device == a.device)))

    def _holds(self, said: dict) -> dict:
        """How many trials like this one would fit now, beside those held, those that wait (they come first), and those
        its asker says are coming."""
        with self.keeper.changed:
            machine, held = self.keeper.machine, self.keeper.asked()
        for coming in said.get("beside") or ():
            other = self._ask(coming, held)
            held.append(Held(other))
        ask = self._ask(said, held)
        if machine is None:
            return {"count": None, "trials": ask.use.trials, "why": "the keeper has not looked at the machine yet",
                    "never": None}
        most = int(said.get("most", 256))
        count = room.holds(ask, held, machine, most=most)
        why = room.fits(ask, [*held, *[Held(ask)] * count], machine)
        self.keeper.held_back(ask.kind, why if count < most else None)
        return {"count": count, "trials": ask.use.trials, "never": room.never(ask, machine), "why": why}

    def _trial(self, line: Line, first: dict) -> None:
        """A trial's line, from its ask for room to its close."""
        ident = str(first["id"])
        folder = self.folder / TRIALS / ident
        with self._count:
            self.line_of[ident] = line
        removed = failed = False
        try:
            if not self._room(line, ident, first, folder):
                return
            while True:
                said = line.receive(None)
                if removed:
                    line.send({"refused": "the trial is removed"})
                    return
                try:
                    answer = self._told(line, ident, said)
                except (NoSuchTrial, Closed):
                    raise
                except Exception as why:  # noqa: BLE001 (a failed move is said, and the trial stays)
                    answer = {"refused": f"{type(why).__name__}: {why}"}
                if answer is None:
                    return
                removed = "removed" in answer and said.get("only") is None
                line.send(answer)
        except NoSuchTrial:
            line.send({"refused": f"the keeper holds no trial {ident}"})
        except Closed:
            pass
        except Exception as why:  # noqa: BLE001 (the keeper's own failure: the trial stays)
            failed = True
            self._log(f"the trial {ident}'s line failed in the keeper: {type(why).__name__}: {why}")
            try:
                line.send({"refused": f"{type(why).__name__}: {why}"})
            except Closed:
                pass
        finally:
            with self._count:
                latest = self.line_of.get(ident) is line
                waits = latest and failed and not removed and ident in self.keeper.trials
                if latest:
                    del self.line_of[ident]
                if waits:
                    self.adopted.setdefault(ident, time.monotonic() + ADOPT_S)
            if latest and not waits:
                self._let_go(ident, folder, removed)

    def _room(self, line: Line, ident: str, first: dict, folder: Path) -> bool:
        """Give the trial its room once it fits, or take it up again. False where it has none: its owner went, or this
        machine could never hold it."""
        if first.get("resume"):
            ask = self._ask(first, [])
            folder.mkdir(parents=True, exist_ok=True)
            with self._count:
                self.adopted.pop(ident, None)
            self.keeper.resume(ident, ask, first.get("owner"), booting=bool(first.get("booting")))
        else:
            with self.keeper.changed:
                machine, held = self.keeper.machine, self.keeper.held()
            ask = self._ask(first, held)
            if machine is not None and (never := room.never(ask, machine)) is not None:
                line.send({"refused": f"this machine could never hold it: {never}", "never": True})
                return False
            folder.mkdir(parents=True, exist_ok=True)
            if not self.keeper.admit(ident, ask, say=lambda why: line.send({"waits": why}), stop=line.closed,
                                     owner=first.get("owner")):
                return False
        layout = self.keeper.laid(stop=line.closed)
        if layout is None:
            return False
        self._said(ident, f"has room ({ask.kind}; worlds on {len(layout.worlds)} CPUs, the rest on {len(layout.rest)})")
        line.send({"room": {"worlds": list(layout.worlds), "rest": list(layout.rest),
                            "interrupts": list(layout.interrupts), "folder": str(folder), "device": ask.device}})
        return True

    def _told(self, line: Line, ident: str, said: dict) -> dict | None:
        """Do what the trial's owner says, and return the answer; None where it went meanwhile."""
        match said.get("say"):
            case "boot":
                return {"boot": True} if self.keeper.boot(ident, stop=line.closed) else None
            case "up":
                self.keeper.up(ident)
                self.place()  # its world moves to the worlds' cores before its owner hears
                self._said(ident, "is up")
                return {"up": True}
            case "ended":
                unwritten = self.keeper.ended(ident, What(said["what"]), draw_s=said.get("draw_s"))
                self._said(ident, f"ended, {said['what']}; the target is {self.keeper.target.share:.0%}"
                                  + (f"; {unwritten}" if unwritten else ""))
                return {"ended": True}
            case "remove":
                only = said.get("only")
                done, left = self.remove(ident, only)
                if only is None:
                    self.keeper.gone(ident)
                    self._said(ident, "is removed" + (f"; left {'; '.join(left)}" if left else ""))
                return {"removed": done, "left": left}
            case other:
                return {"refused": f"a trial's line says boot, up, ended or remove, not {other!r}"}

    def _let_go(self, ident: str, folder: Path, removed: bool) -> None:
        """The trial's line has closed: remove what its owner did not, and its folder of measurements."""
        try:
            if not removed and ident in self.keeper.trials:
                said = "had its owner go: removed"
                try:
                    _, left = self.remove(ident, None)
                    said += f"; left {'; '.join(left)}" if left else ""
                except Exception as why:  # noqa: BLE001 (the sweep finds what is left, by its label)
                    said = f"had its owner go, and its removal failed: {type(why).__name__}: {why}"
                finally:
                    self.keeper.gone(ident)
                    self._said(ident, said)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _said(self, ident: str, what: str) -> None:
        with self.keeper.changed:
            held = sum(1 for trial in self.keeper.trials.values() if trial.state is not State.WAITING)
            waiting = len(self.keeper.trials) - held
        self._log(f"the trial {ident} {what}: {held} with room" + (f", {waiting} waiting" if waiting else ""))

    def _log(self, text: str) -> None:
        try:
            self.say(text)
        except OSError:
            pass

