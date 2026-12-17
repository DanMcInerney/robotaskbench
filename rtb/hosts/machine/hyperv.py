"""Windows' view of Docker's VM's CPUs, from Hyper-V's own counters, read through PDH: how long its virtual CPUs waited for a real one (`WAIT`, in ns a dispatch, over all of them and the
worst), and how busy they were (`RUN`). Docker's VM, under WSL2, is the only VM on the machine. Beside them, the CPU time
of the VM's own process on Windows (`PROCESS`, vmmemWSL), which Windows' busy share holds, so that what's left is Windows'
other work (rtb/trial/stack.py's `outside_vm`). PDH reads it without elevation; the process's own handle needs it (6 November:
OpenProcess on vmmemWSL is refused, access denied).

The VM can't see any of it itself: WSL2 reports no steal, and its /proc/stat counts its own CPUs' time, not whether
Windows gave them a real CPU. The gate counts a second whose wait is over its line as starved (gate.py). Until
1 December 2026 admission also held a stack's start while Windows kept the VM's CPUs waiting or was busy outside
the VM; the machine's keeper, which replaced it, reads the VM's own /proc and cgroups and does not (not checked on
Windows: rtb/keeper/).

It is the Windows host's (windows.py's `vm_counters` and `vm_commit_gb`), behind the host adapter since 29 November
2026, when it moved here from rtb/hosts/realtime/ with nothing in it changed (it can't be run on the machines that
moved it).
"""

from __future__ import annotations

import os

WAIT = r"\Hyper-V Hypervisor Virtual Processor(*)\CPU Wait Time Per Dispatch"
RUN = r"\Hyper-V Hypervisor Virtual Processor(*)\% Total Run Time"
PROCESS = r"\Process(vmmemWSL)\% Processor Time"  # Docker's VM's process, by WSL2's name for it: a CPU's 100 each
MEMORY = r"\Process(vmmemWSL)\Private Bytes"  # what Docker's VM's process holds of Windows' commit
FORMAT = 0x8200  # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100


def vm_commit_gb() -> float | None:
    """What Docker's VM's process holds of Windows' commit now, in GB (`MEMORY`); None with no VM, or no reading."""
    import ctypes
    from ctypes import wintypes

    class Value(ctypes.Structure):  # PDH_FMT_COUNTERVALUE, its value read as a double
        _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]

    pdh, query, counter, value = ctypes.windll.pdh, wintypes.HANDLE(), wintypes.HANDLE(), Value()
    if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)) != 0:
        return None
    try:
        if (pdh.PdhAddEnglishCounterW(query, MEMORY, None, ctypes.byref(counter)) != 0
                or pdh.PdhCollectQueryData(query) != 0
                or pdh.PdhGetFormattedCounterValue(counter, FORMAT, None, ctypes.byref(value)) != 0):
            return None
        return value.value / 2**30
    finally:
        pdh.PdhCloseQuery(query)


class Counters:
    """An open query of `WAIT`, `RUN` and `PROCESS` (`OSError` if Windows has neither of the first two; without the
    third, its share reads None). Each `read` is over the time since the one before, the first since opening. `close`
    ends it."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self._ctypes, self._pdh = ctypes, ctypes.windll.pdh
        self._query, self._wait, self._run = wintypes.HANDLE(), wintypes.HANDLE(), wintypes.HANDLE()
        self._process = wintypes.HANDLE()
        if self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)) != 0:
            raise OSError("PdhOpenQueryW failed")
        for name, counter in ((WAIT, self._wait), (RUN, self._run)):
            if self._pdh.PdhAddEnglishCounterW(self._query, name, None, ctypes.byref(counter)) != 0:
                self.close()
                raise OSError(f"Windows has no counter {name}")
        if self._pdh.PdhAddEnglishCounterW(self._query, PROCESS, None, ctypes.byref(self._process)) != 0:
            self._process = None
        self._pdh.PdhCollectQueryData(self._query)  # the first of each pair a rate needs

    def read(self) -> dict | None:
        """`{"total": ns, "max": ns, "busy": share, "cpus": n, "process": share}`: the VM's CPUs' wait for a real one,
        over all of them and the worst, their busy share and how many they are, and the VM's process's share of all the
        machine's CPU time (None where it couldn't be read); None if the VM's counters couldn't be read, or there's no VM."""
        if self._pdh.PdhCollectQueryData(self._query) != 0:
            return None
        wait, run = self._values(self._wait), self._values(self._run)
        waits = [v for name, v in wait.items() if ":hv vp" in name.lower()]  # `<VM's guid>:Hv VP <n>`, and `_Total`
        runs = [v for name, v in run.items() if ":hv vp" in name.lower()]
        if "_Total" not in wait or not waits or not runs:
            return None
        process = list(self._values(self._process).values()) if self._process is not None else []
        return {"total": round(wait["_Total"]), "max": round(max(waits)), "busy": round(sum(runs) / len(runs) / 100, 4),
                "cpus": len(runs),
                "process": round(sum(process) / 100 / (os.cpu_count() or 1), 4) if process else None}

    def close(self) -> None:
        if self._query:
            self._pdh.PdhCloseQuery(self._query)
            self._query.value = None

    def _values(self, counter) -> dict[str, float]:
        ctypes = self._ctypes
        from ctypes import wintypes

        class Item(ctypes.Structure):  # PDH_FMT_COUNTERVALUE_ITEM_W, its value read as a double
            _fields_ = [("name", ctypes.c_wchar_p), ("status", wintypes.DWORD), ("value", ctypes.c_double)]

        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        self._pdh.PdhGetFormattedCounterArrayW(counter, FORMAT, ctypes.byref(size), ctypes.byref(count), None)  # its size
        buffer = (ctypes.c_byte * size.value)()
        if self._pdh.PdhGetFormattedCounterArrayW(counter, FORMAT, ctypes.byref(size), ctypes.byref(count), buffer) != 0:
            return {}
        items = ctypes.cast(buffer, ctypes.POINTER(Item))
        return {items[i].name: items[i].value for i in range(count.value) if items[i].status in (0, 1)}  # the valid ones
