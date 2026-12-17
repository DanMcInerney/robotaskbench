"""The shares the suite's scripted test clients' boxes have (rtb/box/share.py).

A test whose solver is a script of the test's own (a login, a flood, a probe of the network, a stock client) is
counted by the machine's keeper at what its box is guaranteed (rtb/keeper/room.py), as any solver's is, so the
default share (1 CPU and 2 GiB guaranteed) lets as many of them run together as fit. A client that needs more to do
its work is guaranteed more. Nothing else changes: the keeper's rule, the boots' turns, the gate and every limit are
the same, and so is what the tests judge.
"""

from __future__ import annotations

from ..box.share import Share

TEST_CLIENT = Share()  # a script: a login, a probe, a writer
VIDEO_CLIENT = Share(cpus=2.0, memory_gb=4.0)  # a stock client that decodes the robot's video (the Microduck's WebRTC)
BUSY_CLIENT = Share(cpus=2.0)  # a client whose threads keep the bridge busy (the flood's 8, outside the GIL in zmq)
