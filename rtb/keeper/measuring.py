"""What the keeper measures each second: every trial's containers, found by their labels (wire.py), one stall canary for
the machine, and the machine's own load, memory and disk. The gate reads the samples and the canary's lines from the
trial's folder.

It also puts each container where its part runs now: a world on the worlds' cores once its trial is up, everything else
on the rest. One of a trial the keeper doesn't hold is left where it runs until its owner is back, since the layout has
no room for it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..hosts.realtime import canary as canary_file
from ..hosts.realtime import cgsample
from . import placing
from .engine import Engine, EngineError
from .keeper import Keeper, State
from .room import Machine
from .wire import BOX, KEEPER, OTHER, PART, ROBOT, SAMPLE, TRIAL, TRIALS, WORLD

CANARY = "canary.jsonl"
CANARY_MOST = 1 << 20  # bytes, past which the canary's own file starts again from empty
OTHERS_SMOOTH = 0.3  # the weight of each new reading of what other programs use
DISK_LOOK_S = 30.0


@dataclass
class Seen:
    ident: str
    trial: str
    part: str
    cgroup: str | None
    usage_us: int | None = None
    cpus: str | None = None


class Probe:
    """The machine, as the keeper's container reads it: it has the host's /proc and cgroup namespace, and its own root
    is on Docker's disk."""

    def cpu_times(self) -> tuple[int, int]:
        """(busy, all) so far, in ticks."""
        with open("/proc/stat", encoding="ascii") as f:
            ticks = [int(x) for x in f.readline().split()[1:]]
        return sum(ticks) - ticks[3] - ticks[4], sum(ticks)

    def memory_gb(self) -> tuple[float, float]:
        """(all, available now)."""
        found = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                name, _, rest = line.partition(":")
                if name in ("MemTotal", "MemAvailable"):
                    found[name] = int(rest.split()[0]) / 2**20
        return found["MemTotal"], found["MemAvailable"]

    def disk_free_gb(self) -> float | None:
        try:
            stat = os.statvfs("/")
        except OSError:
            return None
        return stat.f_bavail * stat.f_frsize / 2**30

    def cgroup(self, container: str) -> str | None:
        return cgsample.find(container)

    def usage(self, cgroup: str) -> tuple[int, int] | None:
        """A cgroup's CPU time so far in µs, and the bytes it holds; None once it has gone."""
        try:
            with open(os.path.join(cgroup, "cpu.stat"), encoding="ascii") as f:
                used = next(int(line.split()[1]) for line in f if line.startswith("usage_usec"))
            with open(os.path.join(cgroup, "memory.current"), encoding="ascii") as f:
                return used, int(f.read())
        except (OSError, ValueError, StopIteration):
            return None


@dataclass
class Measuring:
    keeper: Keeper
    engine: Engine
    folder: Path
    ident: str
    cores: tuple[placing.Core, ...]
    probe: Probe = field(default_factory=Probe)
    clock: Callable[[], float] = time.monotonic
    seen: dict[str, Seen] = field(default_factory=dict)
    samplers: dict[str, threading.Thread] = field(default_factory=dict)
    sampled: dict[str, str] = field(default_factory=dict)
    others: float = 0.0
    _times: tuple[int, int] | None = None
    _at: float | None = None
    _disk: tuple[float, float | None] = (-1e9, None)
    _canary: subprocess.Popen | None = None
    _canary_read: int = 0
    _canary_head: dict = field(default_factory=dict)
    _headed: set = field(default_factory=set)
    _placing: threading.Lock = field(default_factory=threading.Lock)

    def start_canary(self) -> None:
        """The machine's one canary, as a child on the CPUs a trial may run on."""
        watched = placing.layout(self.cores, 0.0).watched
        out = self.folder / CANARY
        out.write_text("", encoding="ascii")
        self._canary_read = 0
        script = ("import os, runpy, sys; os.sched_setaffinity(0, {cpus!r}); sys.argv = [{path!r}, {out!r}]; "
                  "runpy.run_path({path!r}, run_name='__main__')").format(
                      cpus=set(watched), path=canary_file.__file__, out=str(out))
        self._canary = subprocess.Popen([sys.executable, "-I", "-c", script])

    def stop_canary(self) -> None:
        if self._canary is not None:
            self._canary.terminate()
            try:
                self._canary.wait(5)
            except subprocess.TimeoutExpired:
                self._canary.kill()
            self._canary = None

    def _copy_canary(self, trials: list[str]) -> None:
        """Add the canary's new lines to each trial's folder. A trial's first line also has what the canary's first
        said: its CPUs, period and priority."""
        try:
            with open(self.folder / CANARY, "rb") as f:
                f.seek(self._canary_read)
                fresh = f.read()
        except OSError:
            return
        whole, _, _ = fresh.rpartition(b"\n")
        if not whole:
            return
        self._canary_read += len(whole) + 1
        lines = []
        for line in whole.decode("utf-8", "replace").splitlines():
            try:
                lines.append(json.loads(line))
            except ValueError:  # cut short as the file was emptied
                continue
        if self._canary_read > CANARY_MOST:
            try:
                os.truncate(self.folder / CANARY, 0)
                self._canary_read = 0
            except OSError:
                pass
        lines = [line for line in lines if isinstance(line, dict)]
        if not lines:
            return
        if not self._canary_head:
            self._canary_head = {k: lines[0][k] for k in ("cpus", "period_ms", "priority") if k in lines[0]}
        for trial in trials:
            first = trial not in self._headed
            self._headed.add(trial)
            target = self.folder / TRIALS / trial / canary_file.OUT
            try:
                with open(target, "a", encoding="ascii") as f:
                    for n, line in enumerate(lines):
                        f.write(json.dumps({**line, **(self._canary_head if first and n == 0 else {})}) + "\n")
            except OSError:
                pass
        self._headed &= set(self.keeper.trials)

    def look(self) -> None:
        now = self.clock()
        try:
            listed = self.engine.containers({KEEPER: self.ident})
        except (OSError, EngineError):
            listed = None  # what was seen stays, and is read again
        if listed is not None:
            self._found(listed)
        used: dict[str, dict[str, float]] = {}
        ours = 0.0
        dt = None if self._at is None else max(1e-3, now - self._at)
        for one in list(self.seen.values()):
            reading = self.probe.usage(one.cgroup) if one.cgroup else None
            if reading is None:
                continue
            usage, held = reading
            trial = used.setdefault(one.trial, {WORLD: 0.0, ROBOT: 0.0, BOX: 0.0, "memory": 0.0,
                                                "box_memory": 0.0, "taken": 0.0})
            if one.usage_us is not None and dt is not None:
                cpus = max(0.0, (usage - one.usage_us) / 1e6 / dt)
                ours += cpus
                if one.part in (WORLD, ROBOT, BOX):
                    trial[one.part] += cpus
            one.usage_us = usage
            trial["taken"] += held / 2**30
            if one.part in (WORLD, ROBOT):
                trial["memory"] += held / 2**30
            elif one.part == BOX:
                trial["box_memory"] += held / 2**30
        for ident, figures in used.items():
            self.keeper.measured(ident, world_cpus=figures[WORLD], robot_cpus=figures[ROBOT],
                                 memory_gb=figures["memory"], taken_gb=figures["taken"],
                                 box_cpus=figures[BOX], box_memory_gb=figures["box_memory"])
        times = self.probe.cpu_times()
        if self._times is not None and times[1] > self._times[1]:
            count = sum(len(core.cpus) for core in self.cores)
            busy = (times[0] - self._times[0]) / (times[1] - self._times[1]) * count
            self.others += OTHERS_SMOOTH * (max(0.0, busy - ours) - self.others)
        self._times, self._at = times, now
        if now - self._disk[0] >= DISK_LOOK_S:
            self._disk = (now, self.probe.disk_free_gb())
        total, free = self.probe.memory_gb()
        self.keeper.look(Machine(self.cores, self.others, total, free, self._disk[1]))
        self.place()
        self._copy_canary([ident for ident, trial in list(self.keeper.trials.items())
                           if trial.state is not State.WAITING])

    def _found(self, listed: list[dict]) -> None:
        """Watch the new containers, sample those that name a file, and forget those that have gone."""
        there = set()
        for row in listed:
            ident, labels = row["Id"], row.get("Labels") or {}
            trial = labels.get(TRIAL)
            if not trial:
                continue
            there.add(ident)
            if ident in self.seen:
                continue
            cgroup = self.probe.cgroup(ident) if row.get("State") == "running" else None
            if cgroup is None:
                continue
            sample = labels.get(SAMPLE)
            if sample:
                out = self.folder / TRIALS / trial / sample
                out.parent.mkdir(parents=True, exist_ok=True)
                thread = threading.Thread(target=cgsample.sample, args=(ident, str(out)), daemon=True)
                thread.start()  # first: one that can't start (the process limit) is tried again the next second
                self.samplers[ident], self.sampled[ident] = thread, trial
            self.seen[ident] = Seen(ident, trial, labels.get(PART, OTHER), cgroup)
        for ident in [ident for ident in self.seen if ident not in there]:
            del self.seen[ident]
        for ident in [ident for ident, thread in self.samplers.items() if not thread.is_alive()]:
            del self.samplers[ident], self.sampled[ident]

    def settle(self, trial: str, wait_s: float = 3.0) -> None:
        """Wait for a removed trial's samplers to write their last lines: its owner then copies the files."""
        deadline = time.monotonic() + wait_s
        for ident, thread in list(self.samplers.items()):
            if self.sampled.get(ident) == trial:
                thread.join(max(0.0, deadline - time.monotonic()))

    def place(self) -> None:
        layout = self.keeper.layout()
        if layout is None:
            return
        worlds, rest = placing.text(layout.worlds), placing.text(layout.rest)
        with self.keeper.changed:
            held = set(self.keeper.trials)
        with self._placing:
            for one in list(self.seen.values()):
                if one.trial not in held:
                    continue
                want = worlds if one.part == WORLD and not self.keeper.booting(one.trial) else rest
                if want and one.cpus != want:
                    try:
                        self.engine.place(one.ident, cpus=want)
                        one.cpus = want
                    except (OSError, EngineError):
                        pass  # gone, or no answer: tried again the next second
