"""A program RTB starts and owns: the live path's agent harness and its unsealed world (rtb/box/solver.py, serve.py),
a fleet's SSH (fleet.py), and, by the same start on Linux (`Starter`), a world's firmware (firmware.py).

**A `Child`** is in a session of its own (`Host.apart`; on Windows a process group of its own), so a terminal's Ctrl-C,
which goes to the whole foreground group, never reaches it: only its owner ends it. It ends whole: `end` kills every
process of its group, whatever the program started and left running, and then reaps it. Until 30 November 2026 a
harness was in RTB's own group, so the Ctrl-C that a run takes as "start nothing more" went to every paid agent too,
and at its allowance only the harness itself was killed.

It is reaped in `end` alone: `poll` and `wait` read how the program ended and leave it in the process table. Its number
is its group's, so until it is reaped no other group can have that number, and `end` can't kill another's. (macOS's
Python has no such look before 3.13, so there a program that ended by itself is reaped as it is seen, and its group is
safe only while something of it runs.)

**It ends with RTB's process on Linux,** however that ends (`Starter`): the kernel kills the program itself, not what it
started in turn, which only `end` reaches. A program that moves itself to another session is out of `end`'s reach too.

**On Windows** it is the program alone, as before: `end` kills it and not what it started, and nothing ends it with
RTB's process. A process group of its own is new there, and not tried.

The standard library and rtb/hosts/machine only.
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

WAIT_MAX_S = 0.05  # between two looks at whether it has ended, at the most, as `subprocess` waits with a time limit


class Starter(threading.Thread):
    """The one thread of a process that starts its children on Linux, each to end with the process, however it ends: the
    program asks the kernel, between its fork and its exec, for SIGKILL when its parent dies (prctl's
    PR_SET_PDEATHSIG, which an exec keeps). The kernel's parent is the thread that forked, not its process, and a child
    may be started by a thread that ends long before it (a served episode's firmware): so every one is started here, in
    a daemon thread, which ends only with the process."""

    PR_SET_PDEATHSIG = 1  # <linux/prctl.h>
    _this: Starter | None = None
    _lock = threading.Lock()

    def __init__(self):
        import ctypes

        super().__init__(name="rtb-starter", daemon=True)
        self.owner = os.getpid()
        self.prctl = ctypes.CDLL(None, use_errno=True).prctl  # found here: the program's side, after the fork, only calls
        self.asked: queue.SimpleQueue[tuple[list[str], dict, Future]] = queue.SimpleQueue()
        self.start()

    @classmethod
    def of_this_process(cls) -> Starter:
        with cls._lock:
            if cls._this is None or cls._this.owner != os.getpid():  # a forked process has none of its parent's threads
                cls._this = cls()
            return cls._this

    def popen(self, argv: list[str], **kw) -> subprocess.Popen:
        """`subprocess.Popen(argv, **kw)`, in this thread: the process, or what starting it raised."""
        started: Future = Future()
        self.asked.put((argv, kw, started))
        try:
            return started.result()
        except BaseException:  # an interrupt as it was started: no one would own it
            if not started.cancel():
                started.add_done_callback(_end_unowned)
            raise

    def run(self) -> None:
        while True:
            argv, kw, started = self.asked.get()
            if not started.set_running_or_notify_cancel():
                continue
            try:
                started.set_result(subprocess.Popen(argv, preexec_fn=self._end_with_the_owner, **kw))
            except BaseException as e:
                started.set_exception(e)

    def _end_with_the_owner(self) -> None:
        """In the program's process, before its exec. An owner that died before the kernel was asked is seen here."""
        if self.prctl(self.PR_SET_PDEATHSIG, int(signal.SIGKILL)) != 0:
            raise OSError("prctl(PR_SET_PDEATHSIG) failed")
        if os.getppid() != self.owner:
            os._exit(1)


def _end_unowned(started: Future) -> None:
    """A program whose starter's caller was interrupted before it had it."""
    if started.exception() is None:
        started.result().kill()


class Child:
    """The program `argv`, started with `subprocess.Popen`'s `kw` and owned (the module's text). It is used as a `Popen`
    is (`pid`, its pipes, `poll`, `wait`, `returncode`), but for its one ending, `end`."""

    def __init__(self, argv: list[str], **kw):
        host = machine.host()
        popen = Starter.of_this_process().popen if host.linux else subprocess.Popen
        self._group = host.posix
        self._status: int | None = None
        self._lock = threading.Lock()
        self._ended = False
        self.args = argv
        self._proc = popen(argv, **host.apart(), **kw)
        self.pid, self.stdin, self.stdout, self.stderr = (self._proc.pid, self._proc.stdin, self._proc.stdout,
                                                          self._proc.stderr)

    @property
    def returncode(self) -> int | None:
        """How it ended, as `Popen` says it, once `poll` or `wait` has seen it end or `end` has ended it."""
        return self._status

    def poll(self) -> int | None:
        """How it ended, or None while it runs."""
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
        """How it ended, once it has; `subprocess.TimeoutExpired` when it hasn't in `timeout` seconds."""
        deadline, pause = None if timeout is None else time.monotonic() + timeout, 0.0005
        while (status := self.poll()) is None:
            left = WAIT_MAX_S if deadline is None else deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(self.args, timeout)
            pause = min(pause * 2, left, WAIT_MAX_S)
            time.sleep(pause)
        return status

    def terminate(self) -> None:
        """Ask it to end (SIGTERM): it alone, so it can close what it started. One that has ended isn't asked. It is
        still owned: `end` follows. (`Popen.terminate` looks first whether it ended, which reaps it. On Windows, which
        has no such signal, this is its kill, as `Popen`'s is.)"""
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
        """Kill it and every process of its group, and reap it. Again, it has nothing more to end."""
        with self._lock:
            if self._ended:
                return
            self._ended = True
            if self._group:
                try:
                    os.killpg(self.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):  # no process of the group is left to kill
                    pass
            else:
                self._proc.kill()
            status = self._proc.wait()
            self._status = status if self._status is None else self._status

    def communicate(self, stdin: str) -> tuple[str, str]:
        """What it printed on (stdout, stderr), both to their ends, given `stdin`; started with its three pipes, in
        text. `Popen.communicate` reaps it, which only `end` may."""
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
