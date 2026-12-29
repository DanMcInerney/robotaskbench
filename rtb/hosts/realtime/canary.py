"""The stall canary: a thread on each CPU a trial may run on, at a real-time priority, sleeps to a deadline every
PERIOD_S and times its own wake-up. Nothing in the fair class can make it late, so a late wake-up is the machine's own
stall, below every process: a hypervisor, an interrupt storm or firmware (gate.py's `host_stalled`).

One runs for the machine, as the keeper's child, on the standard library only. Each second it writes a line: `{"t",
"from": wall s at its end and start, "class": "FIFO" or "fair", "main": the main thread's class, "late_us": the latest
wake-up, "cpu": where, "at": the wall time of the deadline it missed, "max_us": each CPU's latest, "mean_us"}`, with
`"throttled": n` when its own cgroup was held to its quota, or `{"t", "missing": why}`. A thread that hasn't woken yet
is late up to now, so a long stall shows while it lasts.

Where the kernel refuses SCHED_FIFO the threads wake late behind other load too, so each line says its class. The main
thread shares the interpreter's lock with them, so it takes the class first. Not measured in a virtual machine.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import time
from collections import deque

OUT = "host_stall.jsonl"  # in a trial's folder on the keeper, and then in its stack's out
# At the gate's line of 25 ms this catches every stall of 30 or more, the shortest that has killed a robot's program. A
# GPU's driver holds a CPU for 13 to 19 ms as a renderer starts or ends (measured), so the line must be past that.
PERIOD_S = 0.005
PERIOD_NS = round(PERIOD_S * 1e9)
PRIORITY = 20  # SCHED_FIFO's, above every robot's devices process, which would else hold its CPU's canary
LOOK_S = 1.0
PR_SET_TIMERSLACK = 29
CGROUPS = "/sys/fs/cgroup"


class Watch(threading.Thread):
    """One CPU's thread. When the writer changes `gen`, it adds its window so far to `done`, `(latest ns, the deadline
    it missed on the monotonic clock, sum ns, wake-ups)`, and starts the next. It takes its first deadline once `go` is
    set, when every thread has started, or it would read late behind the others' starts."""

    def __init__(self, cpu: int, phase_ns: int, go: threading.Event, stop: threading.Event):
        super().__init__(daemon=True)
        self.cpu, self.phase_ns, self.go, self.stop = cpu, phase_ns, go, stop
        self.gen = 0
        self.done: deque[tuple[int, int, int, int]] = deque()
        self.due = 0
        self.klass: str | None = None  # "FIFO" or "fair", once it runs
        self.error: str | None = None  # why it can't
        self.ready = threading.Event()

    def run(self) -> None:
        try:
            os.sched_setaffinity(0, {self.cpu})  # the calling thread's, on Linux
            klass = take(PRIORITY)
            ctypes.CDLL(None).prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0)
            self.klass = klass
        except (OSError, AttributeError) as e:
            self.error = f"{type(e).__name__}: {e}"
            self.ready.set()
            return
        self.ready.set()
        self.go.wait()
        mono, sleep, period = time.monotonic_ns, time.sleep, PERIOD_NS
        gen, worst, at, total, n = self.gen, 0, 0, 0, 0
        self.due = due = mono() + self.phase_ns + period
        while not self.stop.is_set():
            wait = due - mono()
            if wait > 0:
                sleep(wait / 1e9)
            if self.stop.is_set():
                break
            late = mono() - due
            if late > worst:
                worst, at = late, due
            total += late
            n += 1
            if self.gen != gen:
                gen = self.gen
                self.done.append((worst, at, total, n))
                worst, at, total, n = 0, 0, 0, 0
            # after a stall, the next deadline still ahead, not a burst of those it missed
            due += period * (1 + max(0, late) // period)
            self.due = due


def take(priority: int) -> str:
    """The calling thread at SCHED_FIFO `priority`, and the class it then runs in: "fair" where the kernel refuses
    it."""
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority))  # 0: the calling thread's, on Linux
        return "FIFO"
    except OSError:
        return "fair"


def own_throttled() -> int | None:
    """How many times this process's own cgroup has been held to its CPU quota, or None where it can't be read."""
    try:
        with open("/proc/self/cgroup", encoding="ascii") as f:
            own = next(line[3:].strip() for line in f if line.startswith("0::"))
        for path in (f"{CGROUPS}{own.rstrip('/')}/cpu.stat", f"{CGROUPS}/cpu.stat"):
            if os.path.exists(path):
                with open(path, encoding="ascii") as f:
                    return next((int(line.split()[1]) for line in f if line.startswith("nr_throttled ")), 0)
    except (OSError, StopIteration, ValueError):
        pass
    return None


def watch(out: str, seconds: float | None = None) -> int:
    """Writes a line in `out` each LOOK_S, for `seconds` (None: until ended, or `out`'s folder is gone). 1 when no
    thread could run."""
    main = take(PRIORITY - 1)  # before any thread: from here on no fair-class thread holds the lock
    cpus = sorted(os.sched_getaffinity(0))
    go, stop = threading.Event(), threading.Event()
    threads = [Watch(cpu, i * PERIOD_NS // len(cpus), go, stop) for i, cpu in enumerate(cpus)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.ready.wait(10.0)
    throttled = own_throttled()  # before the first deadline: a hold of its quota from here on is a line's
    go.set()
    try:
        with open(out, "a", encoding="ascii") as f:
            def put(line: dict) -> None:
                f.write(json.dumps({"t": round(time.time(), 3), **line}) + "\n")
                f.flush()

            running = [t for t in threads if t.klass is not None]
            if not running:
                put({"missing": f"no canary thread could run: {threads[0].error if threads else 'no CPU'}"})
                return 1
            klass = "FIFO" if all(t.klass == "FIFO" for t in running) else "fair"
            first = {"cpus": [t.cpu for t in running], "period_ms": PERIOD_S * 1e3, "priority": PRIORITY if klass == "FIFO" else 0}
            end = None if seconds is None else time.monotonic() + seconds
            gen, due, began = 0, time.monotonic() + LOOK_S, time.time()
            while end is None or time.monotonic() < end:
                time.sleep(max(0.0, due - time.monotonic()))
                due += LOOK_S
                if not os.path.isdir(os.path.dirname(os.path.abspath(out))):
                    return 0  # the stack's out is gone, the stack with it
                gen += 1
                for thread in running:  # each ends its window at its next wake-up, a period away at the most
                    thread.gen = gen
                time.sleep(2 * PERIOD_S)
                now_ns, wall = time.monotonic_ns(), time.time()
                offset = wall - now_ns / 1e9  # the wall clock less the monotonic one, s
                worst, total, n = [], 0, 0
                for thread in running:
                    late, at = 0, 0
                    while thread.done:
                        w_late, w_at, w_total, w_n = thread.done.popleft()
                        total, n = total + w_total, n + w_n
                        if w_late > late:
                            late, at = w_late, w_at
                    if thread.due:
                        waiting = now_ns - thread.due  # one that has not woken since: late already by this much
                        if waiting > late:
                            late, at = waiting, thread.due
                    worst.append((late, thread.cpu, at))
                late, cpu, at = max(worst)
                line = {"from": round(began, 3), "class": klass, "main": main, "late_us": late // 1000, "cpu": cpu,
                        "at": round(at / 1e9 + offset, 3), "max_us": [w[0] // 1000 for w in worst],
                        "mean_us": round(total / n / 1000, 1) if n else None, **first}
                held = own_throttled()
                if held is not None and throttled is not None and held > throttled:
                    line["throttled"] = held - throttled
                throttled, began, first = held, wall, {}
                put(line)
        return 0
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=1.0)


if __name__ == "__main__":
    sys.exit(watch(sys.argv[1]))
