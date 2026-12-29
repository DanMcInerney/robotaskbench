"""A program RTB starts and owns, such as an agent's harness, a fleet's SSH or a world's firmware.

A `Child` is in a session of its own, so a terminal's Ctrl-C never reaches it: only its owner ends it, with `end`, which
kills every process of its group and then reaps it. Nothing else reaps it, since until then no other group can have its
number. (macOS's Python can't look without reaping before 3.13.)

An owner's KeyboardInterrupt can come in the middle of a start, so `Child(..., start=False)` makes the hold and no
process, and `start` runs inside the `try` whose `finally` is `end`. On Windows `end` kills the program alone (not
tried).
"""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time
from concurrent.futures import Future

from . import machine

WAIT_MAX_S = 0.05  # at the most, between two looks at whether it has ended


class Starter(threading.Thread):
    """The one thread that starts this process's children. No KeyboardInterrupt reaches it, so a start once begun comes
    to a process its `Future` holds, or to what it raised. On Linux each child asks the kernel for SIGKILL when its
    parent dies. That parent is the thread that forked, not its process, so it must be one that lasts."""

    PR_SET_PDEATHSIG = 1  # <linux/prctl.h>
    _this: Starter | None = None
    _lock = threading.Lock()

    def __init__(self):
        super().__init__(name="rtb-starter", daemon=True)
        self.owner = os.getpid()
        self.ours = {}  # what `Popen` is given besides the caller's
        if machine.host().linux:
            import ctypes

            self.prctl = ctypes.CDLL(None, use_errno=True).prctl  # found here: after the fork, the program only calls it
            self.ours = {"preexec_fn": self._end_with_the_owner}
        self.asked: queue.SimpleQueue[tuple[list[str], dict, Future]] = queue.SimpleQueue()
        self.start()

    @classmethod
    def of_this_process(cls) -> Starter:
        with cls._lock:
            if cls._this is None or cls._this.owner != os.getpid():  # a forked process has none of its parent's threads
                cls._this = cls()
            return cls._this

    def popen(self, argv: list[str], **kw) -> subprocess.Popen:
        started: Future = Future()
        self.ask(argv, kw, started)
        try:
            return started.result()
        except BaseException:  # an interrupt as it was started: no one would own it
            if not started.cancel():
                started.add_done_callback(_end_unowned)
            raise

    def ask(self, argv: list[str], kw: dict, started: Future) -> None:
        """`popen`, without waiting: once, and never if `started` is cancelled first."""
        self.asked.put((argv, kw, started))

    def run(self) -> None:
        while True:
            argv, kw, started = self.asked.get()
            if not started.set_running_or_notify_cancel():
                continue
            try:
                started.set_result(subprocess.Popen(argv, **self.ours, **kw))
            except BaseException as e:
                started.set_exception(e)

    def _end_with_the_owner(self) -> None:
        """In the program's process, before its exec. An owner that died before the kernel was asked is seen here."""
        if self.prctl(self.PR_SET_PDEATHSIG, int(signal.SIGKILL)) != 0:
            raise OSError("prctl(PR_SET_PDEATHSIG) failed")
        if os.getppid() != self.owner:
            os._exit(1)


def _end_unowned(started: Future) -> None:
    if started.exception() is None:
        started.result().kill()


class Child:
    """The program `argv`, used as a `subprocess.Popen` is, but for its start (`start=False` leaves it to the caller)
    and `end`."""

    def __init__(self, argv: list[str], *, start: bool = True, **kw):
        host = machine.host()
        self._group = host.posix
        self._status: int | None = None
        self._lock = threading.Lock()
        self._ended = False
        self.args = argv
        self._kw: dict | None = {**host.apart(), **kw}  # None once its start is asked
        self._started: Future[subprocess.Popen] = Future()  # its process: what it holds is this Child's to end
        if start:
            try:
                self.start()
            except BaseException:  # an interrupt: the caller never has it to end
                self.end()
                raise

    def start(self) -> None:
        kw, self._kw = self._kw, None
        if kw is None:
            raise RuntimeError("a Child is started once")
        Starter.of_this_process().ask(self.args, kw, self._started)
        proc = self._proc
        self.pid, self.stdin, self.stdout, self.stderr = proc.pid, proc.stdin, proc.stdout, proc.stderr

    @property
    def _proc(self) -> subprocess.Popen:
        return self._started.result()

    @property
    def returncode(self) -> int | None:
        return self._status

    def poll(self) -> int | None:
        with self._lock:
            if self._status is None:
                self._status = self._look()
            return self._status

    def _look(self) -> int | None:
        if not hasattr(os, "waitid"):  # no way to look without reaping it
            return self._proc.poll()
        try:
            said = os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:  # something else in the process reaped it
            return self._proc.poll()
        return None if said is None else said.si_status if said.si_code == os.CLD_EXITED else -said.si_status

    def wait(self, timeout: float | None = None) -> int:
        deadline, pause = None if timeout is None else time.monotonic() + timeout, 0.0005
        while (status := self.poll()) is None:
            left = WAIT_MAX_S if deadline is None else deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(self.args, timeout)
            pause = min(pause * 2, left, WAIT_MAX_S)
            time.sleep(pause)
        return status

    def terminate(self) -> None:
        """Ask it to end (SIGTERM), it alone; `end` still follows. `Popen.terminate` would reap one that has ended."""
        with self._lock:
            if not self._ended and self._status is None:
                self._status = self._look()
            if self._ended or self._status is not None:
                return
            if self._group:
                os.kill(self.pid, signal.SIGTERM)
            else:
                self._proc.terminate()

    def end(self) -> None:
        """Kill every process of its group and reap it. A start not begun never begins, and one under way is waited
        for."""
        with self._lock:
            if self._ended:
                return
            runs = not self._started.cancel() and self._started.exception() is None  # waits for a start under way
            self._ended = True
            if not runs:
                return
            proc = self._proc
            if self._group:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):  # no process of the group is left to kill
                    pass
            else:
                proc.kill()
            status = proc.wait()
            self._status = status if self._status is None else self._status

    def communicate(self, stdin: str) -> tuple[str, str]:
        """What it printed on (stdout, stderr), given `stdin`: `Popen.communicate` would reap it. It needs three pipes,
        in text."""
        said: dict[str, str] = {}

        def feed() -> None:
            try:
                self.stdin.write(stdin)
                self.stdin.close()
            except OSError:  # it ended without reading it all
                pass

        threads = [threading.Thread(target=feed, daemon=True),
                   threading.Thread(target=lambda: said.update(err=self.stderr.read()), daemon=True)]
        for thread in threads:
            thread.start()
        out = self.stdout.read()
        for thread in threads:
            thread.join()
        return out, said.get("err", "")
