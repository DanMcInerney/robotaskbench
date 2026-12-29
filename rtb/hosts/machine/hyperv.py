"""Docker's VM's CPUs as Windows sees them, from Hyper-V's counters, read through PDH: how long they waited for a real
CPU, by which the gate calls the host starved, and how busy they were. The VM can't see it: WSL2 reports no steal.
Docker's VM is taken to be the only one on the machine. Not run since it was moved here.
"""

from __future__ import annotations

import os

WAIT = r"\Hyper-V Hypervisor Virtual Processor(*)\CPU Wait Time Per Dispatch"  # ns
RUN = r"\Hyper-V Hypervisor Virtual Processor(*)\% Total Run Time"
PROCESS = r"\Process(vmmemWSL)\% Processor Time"  # Docker's VM's process, by WSL2's name for it: a CPU's 100 each
FORMAT = 0x8200  # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100


class Counters:
    """An open query of `WAIT`, `RUN` and `PROCESS`: `OSError` without the first two, and None for the third's share
    without it. Each `read` is over the time since the one before."""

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
        """`{"total": ns, "max": ns, "busy": share, "cpus": n, "process": share}`: the VM's CPUs' wait, over all of them
        and the worst, their busy share and number, and the VM's process's share of the machine's CPU time. None if
        unread."""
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
