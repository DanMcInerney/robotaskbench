"""The keeper's door: its socket, a thread for each connection, and each trial's line taken through the trial's
moves (wire.py says what is said; keeper.py holds the state).

`Server(keeper, folder, ...)` listens at the folder's socket until `close`, and says each trial's moves in the
keeper's log (`say`). What it needs of the machine it is given, so a test gives its own: `remove(trial, only)`, how a trial's things are removed (cleaning.py's); `use_of(kind,
said)`, what a trial of that kind is counted to use (kinds.py's measured figure, or what its owner says of a kind
never seen); `disk(trial, names)`, a look at what its containers wrote (disk.py's); and `place()`, which puts each
container where its part runs now (measuring.py's).

**A trial whose line closes is removed,** whatever state it was in, while that line is the trial's: its owner died,
or was stopped, and nothing else will remove what it made. Its folder of measurements goes then too, and not before:
its owner copies what it keeps after its things are removed, and then closes. A line its owner took up again
(`"resume"`: it gave up on an answer, rtb/keeper/client.py) is the trial's from then, and the one it left removes
nothing as it closes. A move that fails here (its log unwritten, a container not placed) is answered `refused` and
the trial stays: until 2 December 2026 it closed the line, and so removed a live trial (the review's B3).
**Only its owner's end of the line is its owner's going** (wire.py's `Closed`). A failure of the keeper's own that
ends a line is answered `refused`, and its trial waits for its owner as one found with no line does (below). Until
2 December 2026 any such failure removed the trial: a keeper just started answered the lines taken up again before
its first look at the machine, failed on a layout it did not have yet, and removed three of four live trials (the
review's K1). It answers them after that look now (`Keeper.laid`).
**A trial found with no line** (a keeper before this one died with trials on it: `adopt`) is given `ADOPT_S` for its
owner to take a line again (`"resume"`, which an owner does as soon as its line closes), and is removed after that;
until then it runs where it ran, placed by nobody (rtb/keeper/measuring.py's `place`).
"""

from __future__ import annotations

import shutil
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import kinds, room
from .keeper import Keeper, NoSuchTrial
from .room import Ask, Held, Limits, Share, Use
from .target import What
from .wire import SOCKET, TRIALS, Closed, Line, bind

ADOPT_S = 120.0  # how long a trial found with no line waits for its owner to come back
FIRST_S = 30.0  # for a connection's first line


class Server:
    """The keeper's door (the module's text)."""

    def __init__(self, keeper: Keeper, folder: Path, remove: Callable[[str, list[str] | None], tuple[list[str], list[str]]],
                 use_of: Callable[[str, dict | None], Use], disk: Callable[[str, list[str]], dict] | None = None,
                 say: Callable[[str], None] = lambda text: None, place: Callable[[], None] = lambda: None):
        self.keeper, self.folder, self.remove, self.use_of, self.disk = keeper, Path(folder), remove, use_of, disk
        self.say = say  # the keeper's log: each trial's moves, with how many trials have room then
        self.place = place  # put each container where its part runs now: a trial that came up has its world moved
        self.lines = 0  # connections open now
        self.last = time.monotonic()  # when a connection was last open
        self.adopted: dict[str, float] = {}  # trials found with no line, and until when each is waited for
        self.line_of: dict[str, object] = {}  # each trial's line now: its owner's latest (the module's text)
        self._count = threading.Lock()
        self._closing = threading.Event()
        self.sock = bind(self.folder / SOCKET)
        self.thread = threading.Thread(target=self._accept, name="rtb-keeper-door", daemon=True)
        self.thread.start()

    def close(self) -> None:
        """No connection taken from here on, and the door's thread ended: on Linux a socket closed under a thread
        that waits in its `accept` does not wake it, so the door is shut first (`shutdown`), which does. Until 2
        December 2026 each close left that thread and its socket behind (a test's stand-in keeper, every test)."""
        self._closing.set()
        try:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:  # not listening any more: nothing waits in it
                pass
            self.sock.close()
        finally:
            (self.folder / SOCKET).unlink(missing_ok=True)
        if self.thread is not threading.current_thread():
            self.thread.join(1.0)

    def close_if_idle(self, idle_s: float) -> bool:
        """Closed where no connection has been open and no trial held for `idle_s`, in one move with that looked at:
        a connection that comes as it closes is refused, and its asker starts the next keeper (client.py's `ensure`)."""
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
        """Trials whose containers were found with no line: each has until `ADOPT_S` from now for its owner."""
        now = time.monotonic() if now is None else now
        with self._count:
            for ident in trials:
                if ident not in self.keeper.trials:
                    self.adopted.setdefault(ident, now + ADOPT_S)

    def orphans(self, now: float | None = None) -> set[str]:
        """The adopted trials whose owners did not come back in time: theirs is the keeper's to remove."""
        now = time.monotonic() if now is None else now
        with self._count:  # a line taken up again takes its trial out of `adopted` from its own thread
            late = {ident for ident, until in self.adopted.items() if now >= until}
            for ident in late:
                del self.adopted[ident]
        return late

    def waited_for(self) -> set[str]:
        """The adopted trials whose owners still have time to come back."""
        with self._count:
            return set(self.adopted)

    def _accept(self) -> None:
        while not self._closing.is_set():
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with self._count:
                if self._closing.is_set():  # it closes: its asker starts the next keeper
                    conn.close()
                    return
                # counted as it is taken, in one move with that look: until 2 December 2026 its thread counted it,
                # and an idle end (`close_if_idle`) that came between the two ended the keeper under it
                self.lines += 1
            try:
                threading.Thread(target=self._serve, args=(Line(conn),), name="rtb-keeper-line",
                                 daemon=True).start()
            except RuntimeError as why:  # no thread to be had (the container's process limit): this one alone waits
                with self._count:
                    self.lines -= 1
                conn.close()
                self._log(f"a connection was refused: no thread for it ({why})")

    def _serve(self, line: Line) -> None:
        """A connection's thread, from its first line to its close: `lines` counts it from its door's taking it."""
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
                    line.send(self._disk(first))
                case "trial":
                    self._trial(line, first)
                case other:
                    line.send({"refused": f"a keeper is asked for status, frames, holds, a look at a trial's disk or a "
                                          f"trial's line, not {other!r}"})
        except (ValueError, KeyError, TypeError) as why:  # a first line that is none of the wire's
            try:
                line.send({"refused": f"a line the keeper could not read: {type(why).__name__}: {why}"})
            except OSError:
                pass
        except (Closed, TimeoutError, OSError):
            pass
        finally:
            with self._count:
                self.lines -= 1
                self.last = time.monotonic()
            line.close()

    def _ask(self, said: dict, beside: list[Held]) -> Ask:
        """The trial `said` describes, as the room counts it: its kind's use, its boxes' shares, and of the devices
        that may draw its cameras the one that draws the least for the trials `beside` it."""
        kind = str(said["kind"])
        devices = [str(device) for device in said.get("devices") or ()]
        solver = str(said.get("solver") or "") or None
        use = self.use_of(kind, said.get("use"))
        boxes = tuple(Share(**box) for box in said.get("boxes") or ())
        limits = Limits(**(said.get("limits") or {}))
        cores = float(said.get("cores") or 0.0)
        asks = [self.keeper.kinds.priced(Ask(kind, use, boxes, device, limits, cores,
                                             gl_scene=said.get("gl_scene"), solver=solver))
                for device in devices or [None]]
        if len(asks) == 1:
            return asks[0]
        others = [held.ask for held in beside]
        return min(asks, key=lambda a: (room.scene_wait(a, beside) is not None,
                                        bool(room.frame_wait(a, beside) or room.drawing(a, [*others, a])),
                                        sum(o.use.draw_s for o in others if o.device == a.device)))

    def _holds(self, said: dict) -> dict:
        """How many trials like the one described the machine would take now, beside the trials it holds, those
        that wait at its door, which have their room first, and those its asker says are coming (`beside`), and
        from how many trials of its kind that is known."""
        with self.keeper.changed:
            machine, held = self.keeper.machine, self.keeper.asked()
        for coming in said.get("beside") or ():
            other = self._ask(coming, held)
            # A requested layout has no admission yet. Another kind can reach the
            # keeper first even when the coordinator grants the layout first.
            held.append(Held(other, waiting=bool(other.gl_scene)))
        ask = self._ask(said, held)
        if machine is None:
            return {"count": None, "trials": ask.use.trials, "why": "the keeper has not looked at the machine yet",
                    "never": None}
        count = room.holds(ask, held, machine, most=int(said.get("most", 256)))
        answer = {"count": count, "trials": ask.use.trials, "never": room.never(ask, machine),
                  "why": room.fits(ask, [*held, *[Held(ask)] * count], machine)}
        if room.scene_wait(ask, held):
            answer["scene_wait"] = ask.device
            answer["can_preload"] = room.unpromised_gb(ask, held, machine) >= kinds.CAMERA_GB
        return answer

    def _disk(self, said: dict) -> dict:
        if self.disk is None:
            return {"refused": "this keeper looks at no disk"}
        try:
            trial = str(said["id"])
            names = [str(name) for name in said.get("names") or ()]
            caps = said.get("caps")
            exact = bool(said.get("exact", False))
            if caps is not None or exact:
                try:
                    return {"disk": self.disk(trial, names, caps=caps, exact=exact)}
                except TypeError:
                    pass  # stand-in test doubles accepting only (trial, names)
            return {"disk": self.disk(trial, names)}
        except (OSError, RuntimeError) as why:
            return {"refused": f"{type(why).__name__}: {why}"}

    def _trial(self, line: Line, first: dict) -> None:
        ident = str(first["id"])
        folder = self.folder / TRIALS / ident
        gone = threading.Event()
        mine = object()  # this line, as the trial's: a line its owner takes up again later takes the trial from it
        with self._count:
            self.line_of[ident] = mine

        def owner_gone() -> bool:
            """Whether the line has closed while the trial waits."""
            if not gone.is_set() and line.closed():
                gone.set()
            return gone.is_set()

        removed = failed = False
        try:
            owner = first.get("owner")
            if first.get("resume"):  # a trial that ran on while no keeper held it: it has its room already
                ask = self._ask(first, [])
                folder.mkdir(parents=True, exist_ok=True)
                with self._count:
                    self.adopted.pop(ident, None)
                self.keeper.resume(ident, ask, owner, booting=bool(first.get("booting")),
                                   slot=str(first.get("slot") or "") or None)
            else:
                with self.keeper.changed:
                    machine, held = self.keeper.machine, self.keeper.held()
                ask = self._ask(first, held)
                if machine is not None and (never := room.never(ask, machine)) is not None:
                    line.send({"refused": f"this machine could never hold it: {never}", "never": True})
                    return
                folder.mkdir(parents=True, exist_ok=True)
                if not self.keeper.admit(ident, ask, say=lambda why: line.send({"waits": why}), stop=owner_gone,
                                         owner=owner):
                    return
            layout = self.keeper.laid(stop=owner_gone)  # a keeper just started has not looked at the machine yet
            if layout is None:
                return
            self._said(ident, f"has room ({ask.kind}; worlds on {len(layout.worlds)} CPUs, the rest on "
                              f"{len(layout.rest)})")
            line.send({"room": {"worlds": list(layout.worlds), "rest": list(layout.rest),
                                "interrupts": list(layout.interrupts), "folder": str(folder), "device": ask.device}})
            while True:
                said = line.receive(None)
                if removed:  # all there is left to say is nothing: its owner closes once it has kept what it keeps
                    line.send({"refused": "the trial is removed"})
                    return
                try:
                    match said.get("say"):
                        case "boot":
                            if not self.keeper.boot(ident, stop=owner_gone):
                                return
                            line.send({"boot": True})
                        case "up":
                            self.keeper.up(ident, slot=str(said.get("slot") or "") or None)
                            self.place()  # its world, to the worlds' cores, before its owner hears
                            self._said(ident, "is up")
                            line.send({"up": True})
                        case "ended":
                            unwritten = self.keeper.ended(ident, What(said["what"]), draw_s=said.get("draw_s"))
                            self._said(ident, f"ended, {said['what']}; the target is {self.keeper.target.share:.0%}"
                                              + (f"; {unwritten}" if unwritten else ""))
                            line.send({"ended": True})
                        case "remove":
                            only = said.get("only")
                            done, left = self.remove(ident, None if only is None else [str(name) for name in only])
                            if only is None:
                                removed = True
                                self.keeper.gone(ident)
                                self._said(ident, "is removed" + (f"; left {'; '.join(left)}" if left else ""))
                            line.send({"removed": done, "left": left})
                        case other:
                            line.send({"refused": f"a trial's line says boot, up, ended or remove, not {other!r}"})
                except (NoSuchTrial, Closed):
                    raise
                except Exception as why:  # noqa: BLE001 (a move its table does not hold, or that failed: said, and the
                    # trial stays)
                    line.send({"refused": str(why) if isinstance(why, (RuntimeError, ValueError, KeyError))
                               else f"{type(why).__name__}: {why}"})
        except NoSuchTrial:
            line.send({"refused": f"the keeper holds no trial {ident}"})
        except Closed:  # its owner's end: the one way a trial's owner goes
            pass
        except Exception as why:  # noqa: BLE001 (the keeper's own failure, its line's end: the trial stays)
            failed = True
            self._log(f"the trial {ident}'s line failed in the keeper: {type(why).__name__}: {why}")
            try:
                line.send({"refused": f"{type(why).__name__}: {why}"})
            except Closed:
                pass
        finally:
            kept = False
            with self._count:
                its = self.line_of.get(ident) is mine
                if its:
                    del self.line_of[ident]
                    kept = failed and not removed and ident in self.keeper.trials
                    if kept:  # its owner takes a line again (client.py's `TrialLine`), as one found with no line does
                        self.adopted.setdefault(ident, time.monotonic() + ADOPT_S)
            if its and not kept:
                self._let_go(ident, folder, removed)

    def _let_go(self, ident: str, folder: Path, removed: bool) -> None:
        """The trial's line has closed while it was the trial's: what its owner made is removed, where its owner did
        not have it removed, and its folder of measurements goes."""
        try:
            if not removed and ident in self.keeper.trials:  # its owner went: what it made is the keeper's to remove
                said = "had its owner go: removed"
                try:
                    _, left = self.remove(ident, None)
                    said += f"; left {'; '.join(left)}" if left else ""
                except Exception as why:  # noqa: BLE001 (said; the sweep finds what is left by its label)
                    said = f"had its owner go, and its removal failed: {type(why).__name__}: {why}"
                finally:
                    self.keeper.gone(ident)
                    self._said(ident, said)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _said(self, ident: str, what: str) -> None:
        with self.keeper.changed:
            held = sum(1 for trial in self.keeper.trials.values() if type(trial.state).__name__ != "Waiting")
            waiting = len(self.keeper.trials) - held
        self._log(f"the trial {ident} {what}: {held} with room" + (f", {waiting} waiting" if waiting else ""))

    def _log(self, text: str) -> None:
        """Said in the keeper's log, where it can be: a log that cannot be written decides nothing of a trial."""
        try:
            self.say(text)
        except OSError:
            pass

