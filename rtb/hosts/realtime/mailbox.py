"""The mailboxes of a robot with `Mailbox` nodes: a motor bus whose frames come at hundreds a second or more and never
wait on the world. They are two memfds that can't be resized, which the devices process only hands to a program:
- the published one, where the physics writes each mailbox's newest reply once a step. It is sealed against new writable
  mappings, so the physics process must be its maker;
- the commands one, where the robot's device layer (rtdev.c) leaves a frame in a slot and steps the mailbox's counter.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Protocol

from ..fence import fence
from . import Mailbox, Realtime
from .tables import F_SEAL_FUTURE_WRITE, sealed_memfd

# rtdev.c says the same
MAILBOX_BYTES, MAILBOX_HEAD, SLOTS = 8192, 64, 4


class Boxes(Protocol):
    """The plant's side. `publish` gives a board's reply at the step `t_ns` starts. `command` takes the newest frame the
    program left, and may refuse it by raising: the run goes on, and the refusal is counted."""

    def publish(self, path: str, t_ns: int) -> bytes: ...
    def command(self, path: str, frame: bytes, t_ns: int) -> None: ...


@dataclass
class _Box:
    path: str
    frame: int
    base: int  # in both memfds
    hold_ns: int  # a frame's time on the wire
    node: int  # its place in the robot's nodes
    newest: int = 0  # the published count
    seq: int = 0  # the command's count last seen
    last_ns: int = 0  # when the hand-over before was, on the monotonic clock (the box's making, before the first)


class Mailboxes:
    def __init__(self, robot: Realtime, step_ns: int):
        nodes = [(i, n) for i, n in enumerate(robot.nodes) if isinstance(n, Mailbox)]
        size = max(1, len(nodes)) * MAILBOX_BYTES
        self.publish_fd, self._published = sealed_memfd("rtb-published", size, F_SEAL_FUTURE_WRITE)
        self.commands_fd, self._commands = sealed_memfd("rtb-commands", size)
        self._pub32 = memoryview(self._published).cast("I")
        self._cmd32 = memoryview(self._commands).cast("I")
        self.boxes: list[_Box] = []
        for at, (node, n) in enumerate(nodes):
            if MAILBOX_HEAD + SLOTS * n.frame > MAILBOX_BYTES:
                raise ValueError(f"{n.path}: a frame of {n.frame} bytes doesn't fit a mailbox of {MAILBOX_BYTES}")
            self.boxes.append(_Box(n.path, n.frame, at * MAILBOX_BYTES, n.hold_ns, node=node, last_ns=time.monotonic_ns()))
        self.step_ns = step_ns

    def hand_over(self, plant: Boxes, t_ns: int, arrived: list[int], refuse: Callable[[str, Exception], None]) -> None:
        """At the step `t_ns` starts: publishes each mailbox's reply, counts the frames left since the last step (in
        `arrived`, by node) and gives the newest to the plant."""
        published, commands = self._published, self._commands
        now = time.monotonic_ns()
        for box in self.boxes:
            k = box.newest + 1
            at = box.base + MAILBOX_HEAD + (k % SLOTS) * box.frame
            published[at:at + box.frame] = plant.publish(box.path, t_ns)
            box.newest = k
            fence()
            self._pub32[box.base // 4] = k & 0xFFFFFFFF
            seq = self._cmd32[box.base // 4]
            fence()
            if seq != box.seq:
                # no more frames than the wall time since the last hand-over holds: past that, the counter was written
                # by hand
                arrived[box.node] += min((seq - box.seq) & 0xFFFFFFFF,
                                         1 + max(now - box.last_ns, self.step_ns) // box.hold_ns)
                box.seq = seq
                at = box.base + MAILBOX_HEAD + (seq % SLOTS) * box.frame
                try:
                    plant.command(box.path, commands[at:at + box.frame], t_ns)
                except Exception as e:  # noqa: BLE001 (the plant refuses a frame it can't act on; the run goes on)
                    refuse(f"{box.path}: {type(e).__name__}", e)
            box.last_ns = now

    def close(self) -> None:
        for fd in (self.publish_fd, self.commands_fd):
            os.close(fd)
