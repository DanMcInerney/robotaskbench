"""The physics process's side of the devices process: `HostClient` starts it (devices.py has the messages), paces the
physics' steps on the wall, and keeps what the process pushes. To its report it adds what only the physics knows: how
late each step started, and the frames in a robot's mailboxes.

A process that ended, left an ask unanswered or was silent for SILENT_NS is RTB's own failure (`failed`): it is killed,
which ends the robot's container, and the run is void, or before the ready line the boot fails. In `meet`, only what a
slow or loaded machine can explain is a `BootFailed`, tried again with new containers.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from . import REFERENCE, ROOT, BootFailed, Mailbox, Realtime
from .mailbox import Boxes, Mailboxes
from .tables import Tables
from .world import MAX_CONTROL_MESSAGE, MEET_S, POLLIN, PR_SET_TIMERSLACK, Logs, PollFd, Row, Timespec, ms

HELLO_S = 30.0  # how long the devices process has to start and say so
ASK_S = 5.0  # how long it has to answer an ask that waits on nothing
CLOSE_S = 2.0  # how long it has to end once told to
SILENT_NS = 3_000_000_000  # without a push, past which it has stopped: a row comes each second


def cpu_s(pid: int) -> float | None:
    try:
        ticks = 0
        for one in (pid, *(int(child) for task in Path(f"/proc/{pid}/task").iterdir()
                           for child in (task / "children").read_text().split())):
            fields = Path(f"/proc/{one}/stat").read_text().rsplit(")", 1)[1].split()  # after the name, which may hold spaces
            ticks += int(fields[11]) + int(fields[12])  # fields 14 and 15 of stat
        return round(ticks / os.sysconf("SC_CLK_TCK"), 2)
    except (OSError, ValueError, IndexError):
        return None


class HostClient(Logs):
    """`meet`, then `power_on`, then each step's `advance`, and `close`, whatever failed before it. `module` is the kit's
    devices module, a dotted name or a file's path. A robot with `Mailbox` nodes gives `boxes`, the plant's side of
    them."""

    t0: int | None = None  # the clock's 0, the process's, from the power-on
    t0_wall: int
    made: dict | None = None  # what its models recorded of their making, as its hello says (the Burger's `firmware_wall_s`)
    _process: subprocess.Popen | None = None
    _channel: socket.socket | None = None  # to the process, from `meet` to `close`

    def __init__(self, robot: Realtime, module: str, tables: Tables, config: dict, *, step_ns: int, root: str = ROOT,
                 reference: bool = False, boxes: Boxes | None = None):
        if tables.fd is None:
            raise ValueError("tables with no memfd: the devices process opens the one it is handed")
        if any(isinstance(n, Mailbox) for n in robot.nodes) and boxes is None:
            raise ValueError("a robot with a mailbox and no plant side for it (`boxes`)")
        self._boxes = boxes
        self._mail = Mailboxes(robot, step_ns) if boxes is not None else None
        self.robot, self.module, self.tables, self.config, self.step_ns = robot, module, tables, config, step_ns
        self.root, self.reference = Path(root), reference
        self.reference_dir = self.root / REFERENCE if reference else None
        self._units = (*robot.units, *(robot.reference_units if reference else ()))
        self.failed: dict | None = None
        self._silent = False  # the failure is its silence, from a process that ran still: no answer to an ask in time
        self.exits: dict[str, int] = {}  # a unit's exit, by the launcher's word, as the process pushed it
        self.exit_ns: dict[str, int] = {}  # and when it came, on the host's clock
        self.again: dict[str, int] = {}
        self.launcher_gone = False
        self.launcher_gone_ns: int | None = None  # and when it went, on the host's clock
        self._rows: list[dict] = []  # the process's, as each second ended
        # by the second a step was due in: the most one started late, ns; the frames left in each node's mailbox; and in
        # a match, the longest its own kit's control took, ns
        self._lag: dict[int, int] = {}
        self._left: dict[int, list[int]] = {}
        self._control: dict[int, int] = {}
        self.doubt_ns: int | None = None  # when something last came that the gate may void the run by (`_doubt`)
        self._doubted: set[str] = set()
        self.refused: dict[str, int] = {}  # what the plant refused of a mailbox's frames, by why
        self.first_refusals: list[str] = []  # the first few, for a person reading
        self._heard_ns = 0
        self._asked = 0
        libc = ctypes.CDLL(None)
        self._prctl, self._ppoll = libc.prctl, libc.ppoll
        self._ppoll.argtypes = (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)
        self._ts = Timespec()
        self._poll = (PollFd * 1)()

    def meet(self, wait_s: float = MEET_S) -> None:
        """Starts the devices process and has it meet the launcher, which takes up to `wait_s`."""
        mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:  # the channel's two ends are closed if no process is started to hold one
            mine.setblocking(False)
            fds = (theirs.fileno(), self.tables.fd,
                   *(() if self._mail is None else (self._mail.publish_fd, self._mail.commands_fd)))
            self._process = subprocess.Popen([sys.executable, "-I", "-m", "rtb.hosts.realtime.devices", *map(str, fds)],
                                             pass_fds=fds, stdin=subprocess.DEVNULL)
        except BaseException:
            mine.close()
            theirs.close()
            raise
        theirs.close()
        self._channel, self._poll[0].fd, self._poll[0].events = mine, mine.fileno(), POLLIN
        start = json.dumps({"start": {"robot": self.robot.to_json(), "reference": self.reference, "root": str(self.root),
                                      "module": self.module, "layout": self.tables.layout.to_json(),
                                      "config": self.config}}).encode()
        if len(start) > MAX_CONTROL_MESSAGE:
            raise ValueError(f"a start message of {len(start)} bytes, past a message's {MAX_CONTROL_MESSAGE}")
        self._send(start)
        hello = self._await(lambda m: "hello" in m, HELLO_S)
        if hello is None and self.failed is None:  # it runs still: its models are being made, or it waits for a CPU
            raise BootFailed(f"the devices process didn't say hello in {HELLO_S:g} s and runs still, its models not "
                             f"made yet{self._used()}: the machine is too slow for them, or too loaded")
        if hello is None:
            raise RuntimeError(f"the devices process didn't start: {self._why()}")
        self.made = hello["hello"]["boot"]
        met = self._ask("meet", wait_s + 10.0, wait_s=wait_s)
        if met is None and self._silent:
            raise BootFailed(f"{self._why()}, as it met the robot's launcher{self._made()}")
        if met is None:
            raise RuntimeError(f"the devices process failed as it met the robot's launcher: {self._why()}")
        if not met["met"]:
            raise BootFailed(f"the robot's launcher didn't come, or didn't answer, in {wait_s:g} s{self._made()}")

    def _used(self) -> str:
        used = cpu_s(self._process.pid)
        return "" if used is None else f" ({used:g} s of CPU used by it and its children)"

    def _made(self) -> str:
        return "" if not self.made else f"; its models' own record of their making: {json.dumps(self.made)}"

    def power_on(self) -> None:
        """The clock's 0, with the mailboxes' first replies published before the programs start. No garbage is collected
        from here on: a pause would make a step late."""
        self._prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0)
        gc.collect()
        gc.disable()
        self._hand_over(0)
        try:
            answer = self._ask("power_on", ASK_S)
        except RuntimeError as e:
            raise BootFailed(str(e)) from e
        if answer is None:
            raise BootFailed(f"the devices process failed as the robot powered on: {self._why()}")
        self.t0, self.t0_wall = answer["t0_ns"], answer["t0_wall_ns"]

    def open_gap(self) -> None:
        self._tell("open_gap")

    def close_gap(self) -> None:
        self._tell("close_gap")

    def check(self) -> None:
        """Takes what the process has said, and fails the boot if it has failed."""
        if self.failed is None:
            self._drain()
        if self.failed is not None:
            raise BootFailed(f"the devices process failed: {self.failed['why']}")

    def advance(self, t_ns: int) -> None:
        """Waits until the step at `t_ns` is due on the wall, taking what the process pushes meanwhile, then hands the
        mailboxes over. A late step runs at once. A process that has failed is paced all the same."""
        due = self.t0 + t_ns
        while True:
            wait = max(0, due - time.monotonic_ns())
            if self.failed is None:
                if self._wait(wait, listen=True) > 0:
                    self._drain()
            else:
                self._wait(wait, listen=False)
            if time.monotonic_ns() >= due:
                break
        now = time.monotonic_ns()
        if self.failed is None and now - self._heard_ns > SILENT_NS:
            self._fail(f"the devices process stopped answering: nothing from it for {(now - self._heard_ns) / 1e9:.1f} s",
                       at_ns=self._heard_ns)
        second = t_ns // 1_000_000_000
        self._lag[second] = max(self._lag.get(second, 0), now - due)
        if now - due > self.robot.limits.lag_ms * 1e6:
            self._doubt("late")
        self._hand_over(t_ns)

    def note_control(self, t_ns: int, took_ns: int) -> None:
        second = t_ns // 1_000_000_000
        self._control[second] = max(self._control.get(second, 0), took_ns)

    def _hand_over(self, t_ns: int) -> None:
        if self._mail is not None:
            left = self._left.setdefault(t_ns // 1_000_000_000, [0] * len(self.robot.nodes))
            self._mail.hand_over(self._boxes, t_ns, left, self._refuse)

    def _refuse(self, why: str, detail: object) -> None:
        self.refused[why] = self.refused.get(why, 0) + 1
        if len(self.first_refusals) < 20:
            self.first_refusals.append(f"{why} {str(detail)[:300]}")

    def _wait(self, wait_ns: int, listen: bool) -> int:
        ts = self._ts
        ts.tv_sec, ts.tv_nsec = wait_ns // 1_000_000_000, wait_ns % 1_000_000_000
        return self._ppoll(self._poll if listen else None, 1 if listen else 0, ctypes.byref(ts), None)

    def _drain(self, keep: Callable[[dict], bool] = lambda m: False) -> dict | None:
        """Takes every message that has come, but the one `keep` wants, which is returned."""
        kept = None
        while True:
            try:
                data = self._channel.recv(MAX_CONTROL_MESSAGE, socket.MSG_DONTWAIT)
            except BlockingIOError:
                return kept
            except OSError:  # a reset: as its end closing
                data = b""
            if not data:
                self._fail(f"the devices process ended ({self._exit()})")
                return kept
            self._heard_ns = time.monotonic_ns()
            message = json.loads(data)
            if keep(message):
                kept = message
            else:
                self._take(message)

    def _take(self, message: dict) -> None:
        if "row" in message:
            self._rows.append(message["row"])
            if 0 < self.robot.limits.late_run <= message["row"]["late_run"]:
                self._doubt("answers")
        elif "exit" in message:
            self._doubt(f"exit {message['exit']}")
            self.exits[message["exit"]] = message["code"]
            self.exit_ns[message["exit"]] = message["t_ns"]
        elif "again" in message:
            self.again[message["again"]] = message["code"]
        elif "launcher_gone" in message:
            self.launcher_gone, self.launcher_gone_ns = True, message["t_ns"]
            self._doubt("launcher")
        elif "failed" in message:
            self._fail(f"the devices process failed: {message['failed']}")
        else:
            raise RuntimeError(f"the devices process said what it doesn't say: {message}")

    def _doubt(self, what: str) -> None:
        """The gate may void the run by `what`: the kit asks it, once for each."""
        if what not in self._doubted:
            self._doubted.add(what)
            self.doubt_ns = time.monotonic_ns()

    def _await(self, wanted: Callable[[dict], bool], timeout_s: float) -> dict | None:
        """The message `wanted` picks, within `timeout_s`, the others taken as they come. None if the process failed."""
        end = time.monotonic_ns() + round(timeout_s * 1e9)
        while self.failed is None:
            now = time.monotonic_ns()
            if now >= end:
                return None
            if self._wait(end - now, listen=True) > 0 and (found := self._drain(wanted)) is not None:
                return found
        return None

    def _ask(self, do: str, timeout_s: float, **extra) -> dict | None:
        """The process's answer, or None when it has failed or doesn't answer in time, which fails it."""
        if self.failed is not None:
            return None
        self._asked += 1
        n = self._asked
        self._send(json.dumps({"ask": n, "do": do, **extra}).encode())
        answer = self._await(lambda m: m.get("answer") == n, timeout_s)
        if answer is None:
            self._fail(f"the devices process didn't answer {do} in {timeout_s:g} s", silent=True)
            return None
        if "error" in answer:
            raise RuntimeError(f"the devices process couldn't {do}: {answer['error']}")
        return answer

    def _tell(self, what: str) -> None:
        self._send(json.dumps({"tell": what}).encode())

    def _send(self, data: bytes) -> None:
        if self.failed is not None:
            return
        try:
            self._channel.send(data, socket.MSG_DONTWAIT)
        except OSError as e:  # it isn't reading, or it has gone
            self._fail(f"the devices process doesn't take what it is told: {e!r}")

    def _exit(self) -> str:
        try:
            return f"exit {self._process.wait(timeout=1.0)}"
        except subprocess.TimeoutExpired:
            return "not exited"

    def _why(self) -> str:
        return "it didn't say" if self.failed is None else self.failed["why"]

    def _fail(self, why: str, at_ns: int | None = None, *, silent: bool = False) -> None:
        """The first failure is the run's. `silent`: an ask left unanswered by a process that runs still."""
        if self.failed is not None:
            return
        self._silent = silent
        at = time.monotonic_ns() if at_ns is None else at_ns
        self.failed = {"t_s": round((at - self.t0) / 1e9, 3) if self.t0 is not None else 0.0, "why": why}
        self._process.kill()  # its end of the launcher's channel closes with it, and the robot's container ends
        self._process.wait(timeout=5.0)

    def gap_so_far(self) -> dict | None:
        answer = self._ask("gap", ASK_S)
        return None if answer is None else answer["gap"]

    def ask_kit(self, what: dict) -> dict | None:
        answer = self._ask("kit", ASK_S, what=what)
        return None if answer is None else answer["kit"]

    def report(self) -> dict:
        """The run as both processes saw it, second by second. A process that failed leaves the rows it had pushed."""
        answer = self._ask("report", ASK_S)
        theirs = {"refused": {}, "first_refusals": [], "gap": None} if answer is None else answer["report"]
        rows = {row["t"]: row for row in self._rows}
        if answer is not None:
            rows[theirs["last"]["t"]] = theirs["last"]
        none = [0] * len(self.robot.nodes)
        seconds = []
        for second in sorted({*rows, *self._lag}):
            row = rows.get(second) or Row(t=second, arrived=none).said()  # the process never reported it
            seconds.append({**row, "lag_ms": ms(self._lag.get(second, 0)),
                            "arrived": [a + b for a, b in zip(row["arrived"], self._left.get(second, none))]})
        return {"t0_wall_ns": self.t0_wall, "exits": self.exits,
                "exit_s": {k: round(v / 1e9, 3) for k, v in self.exit_ns.items()}, "again": self.again,
                "launcher_gone": self.launcher_gone,
                "launcher_gone_s": None if self.launcher_gone_ns is None else round(self.launcher_gone_ns / 1e9, 3),
                "gap": theirs["gap"],
                "refused": {k: self.refused.get(k, 0) + theirs["refused"].get(k, 0)
                            for k in {*self.refused, *theirs["refused"]}},
                "first_refusals": [*self.first_refusals, *theirs["first_refusals"]][:20],
                "seconds": seconds, "devices_failed": self.failed,
                **({"control": [[second, ms(self._control[second])] for second in sorted(self._control)]}
                   if self._control else {})}

    def close(self) -> None:
        """Tells the process to end, which closes the launcher's channel and so ends the robot's container."""
        if self._channel is not None:
            self._tell("close")
            try:
                self._process.wait(timeout=CLOSE_S)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._channel.close()
            self._channel = None
        gc.enable()
        if self._mail is not None:
            self._mail.close()
            self._mail = None
