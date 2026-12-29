"""The real-time host's containers: the world's and each robot's, joined by memory volumes and nothing else. A match is
one world with both sides' robots.

A robot's volume is at /run/rtb in its container, and at its own place in the world's (`volume_of`). Inside it is the
volume of its camera's pictures (`CAMERA`), which only the world writes. `network` is the robots', never the world's.

On Windows the VM can't see how long Windows kept its CPUs waiting, which the gate must know, so the stack writes it
each second (`HOST_WAIT`), with the offset between their clocks (`HOST_CLOCK`): they can be seconds apart."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from .. import record
from ..core.root import REPO
from ..hosts import docker_cli, gpus, machine
from ..hosts.docker_cli import LABEL, STEP_S
from ..hosts.machine import hyperv
from ..hosts.realtime import (
    BOOTED,
    CAMERA,
    CAMERA_VOLUME_SIZE,
    HOST_CLOCK,
    HOST_WAIT,
    LAUNCHER,
    MACHINE,
    PYTHON,
    ROBOT_CPU,
    ROOT,
    STACK,
    WORLD_OUT,
    Realtime,
    canary,
    clear_marks,
    evidence,
    volume_of,
)
from ..hosts.realtime.asks import ask_of
from ..hosts.teardown import run_step, say, shielded
from ..install import images
from ..keeper.client import Ask, TrialLine
from ..keeper.target import What
from ..keeper.wire import ROBOT, WORLD
from ..render import start as renderer

VOLUME_SIZE = "256m"  # for logs (shared memory is memfds): what a program logs past this is lost
WORLD_PYTHON = "/rtb/.venv/bin/python"
WORLD_MEMORY = "4g"
# A login can write to what Docker keeps of the robot's programs' output, and the disk's watch doesn't count it
ROBOT_LOG = ("--log-driver", "json-file", "--log-opt", "max-size=64m", "--log-opt", "max-file=1")
BOOT_LOOK_S = 0.5  # how often the world's mark of the boot's end is looked for
ROOM = "room.json"  # in machine/: what the keeper gave the trial, how long it waited, how long its boot took
REMOVE_S = 600.0  # for the keeper to remove the stack's things, its queue's wait included
HOST_LOOK_S = 1.0
CLOCK_TRIES = 3  # reads of the VM's clock, of which the narrowest is kept
CLOCK_EXEC_S = 10.0
HOST_JOIN_S = 5.0  # for the thread that reads Windows' counters to end


def models_args() -> list[str]:
    """The Menagerie models that setup fetched, which robots whose models are not in the world's base are built from."""
    kept = (REPO / "assets" / "cache" / "menagerie").resolve()
    return ["-v", f"{kept}:/rtb-menagerie:ro"] if kept.is_dir() else []


def realtime_args(robot: Realtime) -> list[str]:
    """An rtprio limit for a robot whose devices process runs at a real-time priority (sched(7)). CAP_SYS_NICE would let
    any root process in the world ignore the limit."""
    if not robot.devices_priority:
        return []
    return ["--ulimit", f"rtprio={robot.devices_priority}"]


class Stack:
    """The world's container and that of each of `computers`, by its robot's entity. The world's /out is the host's
    `out`. `renderers` is how many cameras it draws. With `line`, the trial is its owner's: the stack asks for no room
    and removes only its own things.

    A boot tried again is a new stack. `stop` works at any point, more than once."""

    def __init__(self, computers: dict[str, Realtime], out: Path, world_argv: list[str], *,
                 networks: dict[str, str] | None = None, renderers: int = 0, world_args: list[str] | None = None,
                 world_network_args: list[str] | None = None, world_entrypoint: str = WORLD_PYTHON,
                 line: TrialLine | None = None):
        self.tag = tag = uuid.uuid4().hex[:8]
        self.computers, self.out, self.world_argv = computers, Path(out), world_argv
        self.networks, self.renderers, self.world_args = networks or {}, renderers, world_args or []
        self.world_network_args = world_network_args or ["--network", "none"]
        self.world_entrypoint = world_entrypoint
        self.own_trial = line is None
        self.line = line  # None before it has its room and once it is stopped
        self.started = False  # its containers asked of Docker
        self.world_name = f"rtb-world-{tag}"
        end = {r: "" if r == "robot" else f"-{r}" for r in computers}
        self.robot_names = {r: f"rtb-robot-{tag}{end[r]}" for r in computers}
        self.volumes = {r: f"rtb-rt-{tag}{end[r]}" for r in computers}
        self.camera_volumes = {r: f"rtb-rt-{tag}{end[r]}-camera" for r in computers}
        self._host_thread: threading.Thread | None = None  # samples Windows' wait, on Windows
        self._stopping = threading.Event()

    @property
    def robot_name(self) -> str:
        return self.robot_names["robot"]

    def ask(self) -> Ask:
        robot = next(iter(self.computers.values()))
        return ask_of(robot, robot.image, robots=len(self.computers), renderers=self.renderers)

    def admit(self) -> Stack:
        self.out.mkdir(parents=True, exist_ok=True)
        clear_marks(self.out, tuple(self.computers))
        if self.line is None:
            self.line = TrialLine(self.tag, self.ask())
        self._say_room(self.line)
        return self

    def _say_room(self, line: TrialLine, boot_s: float | None = None) -> None:
        """Write what the keeper gave the trial into its record, whole, since it may be read meanwhile."""
        room = record.machine(self.out) / ROOM
        try:
            room.parent.mkdir(parents=True, exist_ok=True)
            written = room.with_name(f"{ROOM}.tmp")
            written.write_text(json.dumps({
                "keeper": line.keeper, "trial": line.trial, "kind": line.ask.kind, **line.room,
                "waited_s": line.waited_s, **({} if boot_s is None else {"boot_s": boot_s})}), encoding="utf-8")
            os.replace(written, room)
        except OSError:  # a failed boot's files were set aside, and the folder with them
            pass

    def _samples(self, robot: str) -> str:
        """The keeper's file of a robot's samples: under the stack's id, since a trial booted twice has two stacks'."""
        return (record.side(Path(self.tag), robot) / ROBOT_CPU).as_posix()

    def start(self) -> Stack:
        try:
            record.prepare(self.out, tuple(self.computers))  # before any of its containers, which run as root
            self.admit()
            began = time.monotonic()
            self.line.boot()  # no more boots at once than their bursts fit
            self._start(self.line, began)
        except subprocess.CalledProcessError as failed:
            self.stop()
            said = (failed.stdout or "") + (failed.stderr or "")
            raise RuntimeError(f"the robot's stack did not start: {said}") from None
        except BaseException:
            self.stop()
            raise
        return self

    def _start(self, line: TrialLine, began: float) -> None:
        # its renderer first: a GPU with no room is the machine's fault, before anything of the stack is made
        drawn = renderer.world_args(line.device or gpus.chosen()) if self.renderers else []
        priority = max(self.computers.values(), key=lambda kit: kit.devices_priority)
        windows = _windows()
        if windows:
            (self.out / HOST_WAIT).write_text("", encoding="ascii")  # there from now on: the gate expects it
            (self.out / HOST_CLOCK).unlink(missing_ok=True)
        for r in self.computers:  # so are each robot's samples, and the machine's canary's lines
            record.side(self.out, r).mkdir(parents=True, exist_ok=True)
            samples = line.folder / self._samples(r)
            samples.parent.mkdir(parents=True, exist_ok=True)
            samples.touch()
        (line.folder / canary.OUT).touch()
        self.started = True
        threading.Thread(target=self._watch_boot, args=(line, began), daemon=True).start()
        for volume, size in (*((v, VOLUME_SIZE) for v in self.volumes.values()),
                             *((v, CAMERA_VOLUME_SIZE) for v in self.camera_volumes.values())):
            docker_cli.docker("volume", "create", "--driver", "local", "--opt", "type=tmpfs", "--opt", "device=tmpfs",
                              "--opt", f"o=size={size},mode=0755", "--label", f"{LABEL}={volume}", *line.labels(ROBOT),
                              volume)
        # the camera's volume after the robot's, which it is inside: Docker mounts by the targets' depth
        mounts = [a for r in self.computers for a in (
            "--mount", f"type=volume,source={self.volumes[r]},target={volume_of(r)}",
            "--mount", f"type=volume,source={self.camera_volumes[r]},target={volume_of(r)}/{CAMERA}")]
        docker_cli.run_container(
            self.world_name, "--pull", "never", "--label", f"{LABEL}={self.world_name}", *line.labels(WORLD),
            *line.cpus(WORLD), *self.world_network_args, "--memory", WORLD_MEMORY, *mounts,
            "-v", f"{self.out}:{WORLD_OUT}", "-v", f"{line.folder}:{MACHINE}:ro",
            "-e", "OMP_NUM_THREADS=1", "-e", "PYTHONPATH=/rtb", "-e", f"{STACK}={self.tag}",
            *realtime_args(priority), *models_args(), *self.world_args, *drawn,
            "--entrypoint", self.world_entrypoint, images.ref("world"), *self.world_argv)
        if windows:  # the offset before the samples, which are placed by it
            (self.out / HOST_CLOCK).write_text(json.dumps(clock_offset(self.world_name)), encoding="utf-8")
            self._host_thread = threading.Thread(target=_sample_host_wait, args=(self.out / HOST_WAIT, self._stopping),
                                                 daemon=True)
            self._host_thread.start()
        for r, kit in self.computers.items():
            docker_cli.run_container(
                self.robot_names[r], "--pull", "never", "--label", f"{LABEL}={self.robot_names[r]}",
                *line.labels(ROBOT, self._samples(r)), *line.cpus(ROBOT), "--network", self.networks.get(r, "none"),
                "--cpus", str(kit.cpus), "--memory", kit.memory, "--memory-swap", kit.memory, "--pids-limit",
                str(kit.pids), *ROBOT_LOG, "--user", "root",
                "--mount", f"type=volume,source={self.volumes[r]},target={ROOT}",
                "--mount", f"type=volume,source={self.camera_volumes[r]},target={ROOT}/{CAMERA},readonly",
                *kit.docker_args, "--entrypoint", PYTHON, images.ref(kit.image), "-I", LAUNCHER, ROOT)

    def _watch_boot(self, line: TrialLine, began: float) -> None:
        """At the world's mark of the boot's end, record how long it took and tell the keeper, which then moves the
        world to the worlds' cores and lets the next trial boot. An owner tells it itself, at the ready line."""
        while not self._stopping.wait(BOOT_LOOK_S):
            if (self.out / BOOTED).exists():
                boot_s = round(time.monotonic() - began, 3)
                if self.own_trial:
                    try:
                        line.up()
                    except (RuntimeError, OSError) as why:  # the trial runs on without the keeper
                        say(f"the keeper was not told that {self.world_name}'s robots are up: {why}")
                self._say_room(line, boot_s)
                return

    def what(self) -> tuple[What, float | None]:
        return evidence.what(self.tag, [record.side(self.out, r) for r in self.computers])

    def world_running(self) -> bool:
        """Whether the world still runs: only Docker's definite word says it stopped."""
        return (seen := docker_cli.state(self.world_name)) is None or seen[0]

    def world_log(self) -> str:
        return docker_cli.logs(self.world_name)

    def wait_world(self, wait_s: float) -> int | None:
        try:
            code = docker_cli.docker("wait", self.world_name, timeout=wait_s, check=False)
        except subprocess.TimeoutExpired:
            return None
        return int(code) if code.isdigit() else None

    def end_world(self) -> None:
        """Kill the world, on an operator's stop. It raises nothing: the stop has others to end."""
        try:
            docker_cli.docker("kill", self.world_name, check=False, timeout=STEP_S)
        except (OSError, subprocess.SubprocessError) as why:
            print(f"{self.world_name} was not killed: {why}", file=sys.stderr, flush=True)

    def stop(self) -> None:
        """Keep the logs, tell the keeper what the run came to, and have it remove everything. Each step runs whether or
        not the one before it failed, and no signal cuts it short."""
        with shielded():
            self._stop()

    def _stop(self) -> None:
        self._stopping.set()
        if self._host_thread is not None:
            self._host_thread.join(timeout=HOST_JOIN_S)  # its file closed, so a boot tried again can move it
        line, started = self.line, self.started
        self.line, self.started = None, False
        if line is None:
            return
        log = record.machine(self.out) / "teardown.log"
        if started:
            self._keep_logs()
        if started and self.own_trial:
            run_step(lambda: line.ended(*self.what()), log)

        def remove() -> None:
            mine = [self.world_name, *self.robot_names.values(), *self.volumes.values(), *self.camera_volumes.values()]
            _, left = line.remove(None if self.own_trial else mine, timeout_s=REMOVE_S)
            if left:
                raise RuntimeError(f"the keeper could not remove all of the stack {self.world_name}: {'; '.join(left)}")

        run_step(remove, log)
        run_step(lambda: line.keep(record.machine(self.out), self.tag), log)  # after its containers, for the last lines
        if self.own_trial:
            run_step(line.close, log)

    def _keep_logs(self) -> None:
        how = "exit {{.State.ExitCode}}, OOMKilled {{.State.OOMKilled}}"
        launchers = ((name, record.robot(self.out, r) / "launcher.log") for r, name in self.robot_names.items())
        for name, file in ((self.world_name, record.world(self.out) / "world.log"), *launchers):
            try:
                file.parent.mkdir(parents=True, exist_ok=True)
                ended = docker_cli.docker("inspect", "-f", how, name, check=False, timeout=STEP_S)
                file.write_text(f"{docker_cli.logs(name)}{ended}\n", encoding="utf-8")
            except (OSError, subprocess.TimeoutExpired):
                pass

    def __enter__(self) -> Stack:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def clock_offset(container: str, tries: int = CLOCK_TRIES) -> dict:
    """The VM's clock less this machine's (`offset_s`), read between two reads of this machine's: the narrowest of
    `tries`. Without it the gate can place none of Windows' samples."""
    best, why = None, None
    for _ in range(tries):
        before = time.time()
        try:
            vm = float(docker_cli.docker("exec", container, "date", "+%s.%N", timeout=CLOCK_EXEC_S))
        except (subprocess.SubprocessError, ValueError) as e:
            why = f"{type(e).__name__}: {e}"
            continue
        after = time.time()
        if best is None or after - before < best[1] - best[0]:
            best = (before, after, vm)
    if best is None:
        return {"offset_s": None, "why": why}
    before, after, vm = best
    return {"offset_s": round(vm - (before + after) / 2, 4), "error_s": round((after - before) / 2, 4)}


def _windows() -> bool:
    return machine.host().windows


def _sample_host_wait(path: Path, stop: threading.Event) -> None:
    """Write each second how long Windows kept the VM's CPUs waiting (ns): over all (`total`) and the worst (`max`).
    `others`, Windows' own busy share, shows whether its other work took them. The gate reports counters it can't
    see."""
    try:
        counters = hyperv.Counters()
    except OSError:
        return
    try:
        before = machine.host().cpu_times()
        with open(path, "a", encoding="ascii") as f:
            while not stop.wait(HOST_LOOK_S):
                now, after = counters.read(), machine.host().cpu_times()
                if now is not None:
                    busy = (after[0] - before[0]) / (after[1] - before[1]) if after[1] > before[1] else 0.0
                    f.write(json.dumps({"t": round(time.time(), 3), "total": now["total"], "max": now["max"],
                                        "busy": now["busy"], "others": outside_vm(busy, now)}) + "\n")
                    f.flush()
                before = after
    finally:
        counters.close()


def outside_vm(busy: float, vm: dict | None) -> float | None:
    """Windows' busy share outside Docker's VM: `busy` less the VM's process's (vmmemWSL) or, where that wasn't read,
    its CPUs' run time (measured: the two agree within 0.006)."""
    if vm is None:
        return None
    own = vm.get("process")
    if own is None:
        own = vm["busy"] * vm["cpus"] / (os.cpu_count() or 1)
    return round(max(0.0, busy - own), 4)
