"""Windows itself, where `rtb` runs beside Docker Desktop, whose containers are in a WSL2 VM under Hyper-V. Not run
since it was moved here. Windows' CPUs are counted and not told apart."""

from __future__ import annotations

import subprocess

from . import Host, Memory


class Windows(Host):
    kind = "windows"
    windows = True

    def cpu_times(self) -> tuple[int, int]:
        """The machine's CPU time so far, (busy, all), in its own unit."""
        import ctypes
        from ctypes import wintypes

        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise OSError("GetSystemTimes failed")
        idle_t, kernel_t, user_t = ((t.dwHighDateTime << 32) | t.dwLowDateTime for t in (idle, kernel, user))
        return kernel_t + user_t - idle_t, kernel_t + user_t  # the kernel's time holds the idle's

    def memory(self) -> Memory:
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
        return Memory(status.ullTotalPhys / 2**30, status.ullAvailPageFile / 2**30,
                      "Windows' commit free (GlobalMemoryStatusEx's page file available)")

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

    def apart(self) -> dict:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}

