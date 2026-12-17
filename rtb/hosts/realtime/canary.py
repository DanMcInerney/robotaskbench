"""The stall canary: one thread on each CPU this
process may run on, at a real-time priority, sleeping to a deadline every PERIOD_S and timing its own wake-up. Each
second it writes, as a line of `OUT` in the stack's out, the latest any of them woke and on which CPU. A thread that
only sleeps and wakes is late for one reason: its CPU did not run it. At a real-time priority nothing in the fair class
can be that reason, so a late wake-up with no RTB cgroup waiting for a CPU is the machine's own stall, below every
process: a hypervisor that gave the CPU to another guest (WSL2's, a Mac's VM, a cloud's), an interrupt storm, or
firmware. The gate voids such a second by name, on any host, by one mechanism; Hyper-V's own counters, which only a
Windows host has, stay beside it (rtb/hosts/machine/hyperv.py).

The standard library only, run by the world's image's Python as a file (`python3 -I canary.py OUT`), so it imports
nothing of RTB. **One runs for the machine** (1 December 2026): the keeper starts it as its child
(rtb/keeper/measuring.py), on the CPUs a trial may run on, in the keeper's container, whose `--ulimit rtprio` lets a
process without CAP_SYS_NICE take SCHED_FIFO up to PRIORITY, and copies each of its lines into the folder of every
trial that has room then. Until then each stack's sampler ran one of its own on every CPU, and eight stacks' cost
eight times one's. It runs until it is ended, or its out's folder is gone.

**The class.** SCHED_FIFO at PRIORITY, above any robot's devices process (`Realtime.devices_priority`, the Burger's
10), which would else hold its CPU's canary through each of its bursts. Where the kernel refuses (no rtprio limit, a
rootless Docker, a kernel with real-time group scheduling), the threads stay in the fair class, and each line says so
(`class`): a fair thread also wakes late behind other processes' load, which is why the gate's rule asks for no
pressure in RTB's own cgroups before it calls a late wake-up the machine's. Each thread's timer slack is 1 ns.

**What a line holds:** `{"t": wall s at its end, "from": wall s at its start, "class": "FIFO" or "fair", "late_us":
the latest wake-up of the second, "cpu": where, "at": the wall time of the deadline it missed, "max_us": each CPU's
latest, in `cpus`' order, "mean_us": the mean over all wake-ups}`, the first line with `cpus`, `period_ms` and
`priority` too, and each with `"main"`, the class of the process's main thread, as `class` is of the others';
`"throttled": n` when this process's own cgroup was held to its quota n times in the second (the gate then judges
nothing by that line); or `{"t", "missing": why}` when it
could not run at all. A thread that has not woken since the second before is still late as the line is written, and
counted so (the deadline it is waiting for, to now), so a stall longer than a second shows while it lasts.

**Its reach.** A stall of length L on a CPU shows as a wake-up late by L less at most PERIOD_S: the deadline falls
inside it. The threads' deadlines are spread over the period, so no two wake at once and wait for each other (they
share one interpreter lock, each holding it for microseconds between sleeps). If a stall catches a thread in the
microseconds it holds the lock, every thread reads late at once: the stall is real, the CPU named may not be its own.

**Its main thread.** The threads share the interpreter's lock with the process's main thread, and a thread that waits
for the lock waits for whoever holds it, so the main thread runs in SCHED_FIFO too (`take`), one priority under
theirs, before it makes any of them: in the fair class, where it was until 30 November 2026, it could lose its CPU to
any load while it held the lock, a solver's too. Each thread takes its first deadline only once every thread has
started (`Watch`'s text), and the keeper's container, which runs it, has no CPU quota: a main thread held to a quota
while it held the lock held every thread with it (a stack's sampler's container, which ran it until 1 December 2026,
was given a quota it did not reach for that).

**Its reach under a load, measured** on a DGX Spark (20 CPUs, Linux 7.0, 30 November 2026), in a container as a stack's
sampler's, a minute under each load, beside one with its main thread in the fair class as it was. The loads were
containers as an agent's (4 CPUs, 8 GiB, no capability added), each past its quota or at its disk: one of 64 spinning
processes, with its own four cores and without; five and eight of those, which fill the 20 CPUs; five each of
processes forked as fast as they go, of memory mapped, touched and given back, and of UDP over loopback; two that
write and sync files; and five of all of it at once. An agent waited 583 ms or more of a second at the median under
each of them but the files. The latest wake-up of any second, over every CPU, was 2.95 ms under a load and 2.98 idle,
and 3.02 with the main thread as it was: no flood made it late, and none caught the main thread with the lock in those
minutes, which its class now rules out. No solver's container can take a real-time class (none has an rtprio limit or
CAP_SYS_NICE). In the judged seconds of the 76 runs on record with a canary (its main thread as it was; 14 of them
with an agent's container), it was 3.53 ms at the most. Outside judged seconds, the second or third line of nine
sealed stacks read 12 to 19 ms, on two CPUs of 20. Since 1 December 2026 it is known why: the GPU's driver holds two
CPUs that long whenever a drawing context is made or closed, which each stack's own camera did as it started and
ended until its device's renderer drew them all (rtb/render/: a context is now made as a world's scene loads). Not
measured: a virtual machine, where a full guest may be given less of its host, another machine, and a load made by a
login inside a robot's container.

**Its cost and its reach, measured** on a 20-CPU ARM64 workstation (Linux 7.0): 0.081 of a CPU and 7 MiB a stack (14.53 s of CPU in 180 s: 2,000 wake-ups a
second in Python), so 8 stacks cost 0.65 of a CPU. Idle in FIFO, the latest wake-up of a second over all its CPUs
was 0.85 to 1.23 ms (median 0.91, p99 1.13) in 180 s, and the mean of all of them 0.21 ms; in the fair class under
the old 0.2-CPU quota, 1.9 ms at the median and 4.1 at p99. A busy SCHED_FIFO thread of priority 30 on one CPU for
0.2 s read 195.4 ms late on that CPU; the process stopped (SIGSTOP) for 0.3 s read 333.0 ms on every CPU. On an idle
machine it does not single out the CPUs that take the GPU's interrupts (a DGX Spark's 0 and 12): the CPUs that read the
latest (1, 10 and 11: 0.73 to 0.91 ms, the mean of each second's latest, against 0.42 to 0.63 elsewhere) are three of
its ten small cores. Those figures are a stack's own canary's at a period of 10 ms.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import time
from collections import deque

OUT = "host_stall.jsonl"  # in a trial's folder on the keeper, and then in its stack's out: the canary's lines (gate.py)
# How often each CPU's thread wakes. 5 ms catches every stall of 30 ms or more at the gate's line (25 ms: a wake-up
# is late by the stall less a period at the most), the shortest that has killed a robot's program (the Burger's
# DynamixelSDK waits about 35 ms). It was 10 ms, and the line 20, until 1 December 2026: a GPU's driver holds a CPU
# for 13 to 19 ms as a drawing context is made or closed (rtb/render/scene.py), which no robot's
# program notices, and under a line of 20 one such hold read 19.9 and another 20.2. One canary a machine can afford
# the shorter period, where one a stack could not.
PERIOD_S = 0.005
PRIORITY = 20  # SCHED_FIFO's, above every robot's devices process (the module's text)
LOOK_S = 1.0
PR_SET_TIMERSLACK = 29
CGROUPS = "/sys/fs/cgroup"


class Watch(threading.Thread):
    """One CPU's thread (the module's text). `gen` is the writer's: when it changes, the thread adds its window so far
    to `done`, `(latest ns, the deadline it missed on the monotonic clock, sum ns, wake-ups)`, and starts the next.
    `due` is the deadline it sleeps to, which the writer reads for a thread that has not woken. Its first deadline is
    taken once `go` is set, when every thread has started: a thread that took it as it started would wait for the
    interpreter's lock behind the others' starts and read late (a stack on a DGX Spark, 29 November 2026: 72 ms on the CPU
    whose thread started first, 63 ms on the 13th, under a millisecond from then on)."""

    def __init__(
        self,
        cpu: int,
        phase_ns: int,
        priority: int,
        period_ns: int,
        go: threading.Event,
        stop: threading.Event | None = None,
    ):
        super().__init__(daemon=True)
        self.cpu, self.phase_ns, self.priority, self.period_ns, self.go = cpu, phase_ns, priority, period_ns, go
        self.stop = stop or threading.Event()
        self.gen = 0
        self.done: deque[tuple[int, int, int, int]] = deque()
        self.due = 0
        self.klass: str | None = None  # "FIFO" or "fair", once it runs; an error's text in `error` if it cannot
        self.error: str | None = None
        self.ready = threading.Event()

    def run(self) -> None:
        try:
            os.sched_setaffinity(0, {self.cpu})  # the calling thread's, on Linux
            self.klass = take(self.priority)
            ctypes.CDLL(None).prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0)
        except (OSError, AttributeError) as e:
            self.error = f"{type(e).__name__}: {e}"
            self.ready.set()
            return
        self.ready.set()
        self.go.wait()
        mono, sleep, period = time.monotonic_ns, time.sleep, self.period_ns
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
            # the next deadline on the grid; after a stall, the next one still ahead, not a burst of those it missed
            due += period * (1 + max(0, late) // period)
            self.due = due


def take(priority: int) -> str:
    """The calling thread at SCHED_FIFO `priority`: the class it then runs in, "FIFO", or "fair" where the kernel
    refuses it (no rtprio limit) and leaves it as it was."""
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority))  # 0: the calling thread's, on Linux
        return "FIFO"
    except OSError:
        return "fair"


def own_throttled() -> int | None:
    """How many times this process's own cgroup has been held to its CPU quota (`cpu.stat`'s `nr_throttled`), under
    either cgroup namespace; None where it cannot be read."""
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


def watch(out: str, seconds: float | None = None, period_s: float = PERIOD_S, priority: int = PRIORITY) -> int:
    """Each LOOK_S a line in `out` (the module's text), for `seconds` (None: until ended, or until `out`'s folder is
    gone): 0; 1 when no thread could run, said in the file."""
    main = take(priority - 1)  # before any thread: from here on no fair-class thread holds the lock (the module's text)
    cpus = sorted(os.sched_getaffinity(0))
    period_ns = round(period_s * 1e9)
    go, stop = threading.Event(), threading.Event()
    threads = [Watch(cpu, i * period_ns // len(cpus), priority, period_ns, go, stop) for i, cpu in enumerate(cpus)]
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

            running = [t for t in threads if t.klass is not None and t.error is None]
            if not running:
                put({"missing": f"no canary thread could run: {threads[0].error if threads else 'no CPU'}"})
                return 1
            klass = "FIFO" if all(t.klass == "FIFO" for t in running) else "fair"
            first = {"cpus": [t.cpu for t in running], "period_ms": period_s * 1e3, "priority": priority if klass == "FIFO" else 0}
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
                time.sleep(2 * period_s)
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
    sys.exit(watch(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None,
                   *(float(a) for a in sys.argv[3:4])))
