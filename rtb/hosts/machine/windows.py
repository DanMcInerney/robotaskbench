"""Windows itself (the package's text), where `rtb` runs beside Docker Desktop, whose containers are in a WSL2 VM
under Hyper-V. Each method is the code that stood behind a `sys.platform == "win32"` or an `os.name == "nt"` before
the adapter, moved here as it was (29 November 2026), so Windows keeps working where it worked: the commit that is
free and the machine's CPU time (what the suite sizes its workers by), a file's lock (rtb/kits/firmware_build.py and
the cameras' drawing turn until 1 December 2026), a process's resident memory (rtb/core/bridge.py), a venv's Python
(rtb/testing/suite.py), a child apart from the console's Ctrl-C (rtb/hosts/docker_cli.py's `APART`), and Hyper-V's
counters for the VM (hyperv.py).

Nothing here has been run since it moved: the wave that moved it had only ARM64 Linux machines. Windows' CPUs are
counted and not told apart (`Host.cpus`), since no code read their classes before; Docker's count of its VM's is
`Host.docker`'s.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from . import Host, Memory, hyperv


class Windows(Host):
    kind = "windows"
    windows = True
    posix = False

    def virtualisation(self) -> str:
        return "unread"  # Windows itself: Docker's containers are in a WSL2 VM, which `docker()`'s kernel names

    # ---- its CPUs and memory

    def cpu_times(self) -> tuple[int, int]:
        import ctypes
        from ctypes import wintypes

        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise OSError("GetSystemTimes failed")
        idle_t, kernel_t, user_t = ((t.dwHighDateTime << 32) | t.dwLowDateTime for t in (idle, kernel, user))
        return kernel_t + user_t - idle_t, kernel_t + user_t  # the kernel's time holds the idle's

    def _status(self):
        import ctypes
        from ctypes import wintypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        *((name, ctypes.c_ulonglong) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                                 "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                                 "ullAvailExtendedVirtual"))]

        status = MemoryStatusEx(dwLength=ctypes.sizeof(MemoryStatusEx))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return status

    def memory(self) -> Memory:
        status = self._status()
        return Memory(status.ullTotalPhys / 2**30, status.ullAvailPageFile / 2**30,
                      "Windows' commit free (GlobalMemoryStatusEx's page file available)")

    def free_gb(self) -> float:
        return self._status().ullAvailPageFile / 2**30

    def memory_ceiling_gb(self) -> float:
        return self._status().ullTotalPageFile / 2**30

    # ---- Docker's VM

    def vm_counters(self):
        try:
            return hyperv.Counters(), None
        except OSError as e:
            return None, f"{type(e).__name__}: {e}"

    def vm_commit_gb(self) -> float | None:
        return hyperv.vm_commit_gb()

    # ---- its own way

    def _lock_file(self, f, wait: bool = False, shared: bool = False) -> bool:
        import msvcrt

        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)  # LK_LOCK: 10 s, then raises
            return True
        except OSError:
            return False

    def _unlock_file(self, f) -> None:
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

    def resident_bytes(self) -> int:
        import ctypes

        counters = (ctypes.c_size_t * 9)()  # PROCESS_MEMORY_COUNTERS: its size first, the working set third
        counters[0] = ctypes.sizeof(counters)
        ctypes.windll.kernel32.K32GetProcessMemoryInfo(ctypes.c_void_p(-1), counters, ctypes.sizeof(counters))
        return counters[2]

    def venv_python(self, venv: Path) -> Path:
        return Path(venv) / "Scripts" / "python.exe"

    def apart(self) -> dict:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}

