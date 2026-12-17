"""A full memory barrier, for the records two processes share through memory and the counters that say a record is whole:
the tables (realtime/tables.py), the mailboxes (realtime/mailbox.py) and the firmware's exchange (firmware.py). A writer
writes its record, `fence()`, then the counter; a reader reads the counter, `fence()`, the record, `fence()`, and the
counter again.

On x86-64 a word's stores reach another processor in program order, and its loads aren't reordered with each other,
which is all those counters ask, so `fence` does nothing there. ARM64 reorders both: there it is C11's
`atomic_thread_fence(memory_order_seq_cst)` (a `dmb ish`), from libatomic, which Ubuntu's ROS base and its desktop have.
It imports nothing until the first call, so any host can import the modules that call it.
"""

from __future__ import annotations

import platform

TSO = ("x86_64", "amd64", "i386", "i686", "x86")  # the machines whose stores and loads keep their program order
SEQ_CST = 5  # memory_order_seq_cst, in C11's enum


def _nothing() -> None:
    pass


def _load():
    machine = platform.machine().lower()
    if machine in TSO:
        return _nothing
    import ctypes
    import ctypes.util

    name = ctypes.util.find_library("atomic") or "libatomic.so.1"
    try:
        fence = ctypes.CDLL(name).atomic_thread_fence
    except (OSError, AttributeError) as e:
        raise RuntimeError(f"a {machine} machine needs libatomic's atomic_thread_fence for the memory two processes share "
                           f"(Ubuntu's libatomic1): {e}") from e
    fence.argtypes, fence.restype = [ctypes.c_int], None
    return lambda: fence(SEQ_CST)


_fence = None


def fence() -> None:
    """Every load and store before it is done, for every processor, before any after it."""
    global _fence
    if _fence is None:
        _fence = _load()
    _fence()
