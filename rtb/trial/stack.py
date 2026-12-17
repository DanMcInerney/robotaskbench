"""The two containers of the real-time host, on the host: the robot's and the world's, joined
by a tmpfs volume at /run/rtb and, inside it at /run/rtb/camera, a second one the world writes and the robot's container
has read-only, for a camera's pictures (`CAMERA`), and nothing else. Every `docker` goes through RTB's one door
(rtb/hosts/docker_cli.py's `docker`).

`Stack(robot, out, world_argv)` starts both and `stop` removes them and the volumes. `network` is the robot's: `none` for a
bench, the episode's for a sealed run, where the robot's container has its own address (a sealed match's: each robot's on
its own side's network). The world has none, ever, and no capability added to Docker's default set: for a robot whose
devices process runs at a real-time priority (`Realtime.devices_priority`, the Burger's), an rtprio limit of that priority
(`realtime_args`), which a match's one world takes once for both its devices processes.

**A stack is a trial's, on its machine's keeper** (rtb/keeper/): it starts when the keeper has room for its trial
(`admit`: the trial's line, rtb/keeper/client.py's `TrialLine`, its own or the one its owner gives it, a seal's),
then when it is its turn to boot (`start`). What the keeper gave it goes in `out`'s `machine/` (`ROOM`: where its
parts run, what draws its cameras, how long it waited), as what the keeper measured of it does as it stops
(rtb/record). Everything it makes carries the trial's labels: by them the keeper puts the
world on the worlds' cores once the trial is up, and everything else of it on the rest, where the world boots
too; samples each robot's container (`ROBOT_CPU`) into the trial's folder, which the world has at MACHINE beside the
machine's stall canary's lines (`measured`); and removes it all. As the world marks its robot's boot's end (`BOOTED`
in `out`) a stack that is its own trial tells the keeper it is up, so its world moves to the worlds' cores and the
next trial boots (a seal's says so itself, at its world's ready line); as it stops, what its world's gate found of
the run (evidence.py's `what`), which is what moves the machine's target. Until 1 December 2026 each stack waited on lock files in the cache (admission.py), ran a
sampler's container for each robot and a stall canary of its own, and removed its own containers.

On a Windows host the stack also writes, each second until it stops, how long Windows kept the VM's CPUs waiting to run
(`HOST_WAIT` in `out`): over all of them (`total`) and its worst (`max`), their busy share beside it
(rtb/hosts/machine/hyperv.py), and Windows' own outside the VM (`others`, recorded only). The VM can't see that itself,
and the gate counts a second over its line as starved (gate.py). Those samples are stamped by Windows' clock, and the
world's seconds by the VM's, which can be seconds apart (WSL2's clock after the machine sleeps): so once the world's
container runs, the stack measures the VM's clock less Windows' (`HOST_CLOCK` in `out`), the narrowest of CLOCK_TRIES
reads of `date` there between two of Windows' clock, before its first sample. On a Linux host there's no VM between, and
the world's cgroup's own wait sees every process on the machine.

**A match's stack** (`robots` a and b: versus, two robots of one kit against one world) is one world and, for each side,
its own robot's container and volume: each robot's volume is at ROOT in its own container, as a lone robot's, and
at its side's place in the world's (`volume_of`); each robot's samples are in its side's folder (`out_of`). The world
boots both at once (kit.py's `JointBoot`) and marks the one boot's end, so the stack is one trial of two robots, and
both boot inside it. Its containers all go together. Sealed (rtb/trial/trial.py), each robot's container is on its
own side's network (`network`, by side).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .. import record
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
    out_of,
    volume_of,
)
from ..hosts.realtime.asks import CameraAsk, ask_of
from ..hosts.teardown import run_step, say, shielded
from ..install import images
from ..keeper.client import TrialLine
from ..keeper.wire import ROBOT, WORLD
from ..moves import no_move, refused
from ..render.start import place_world_args, world_args

VOLUME_SIZE = "256m"  # the logs', since the shared memory is memfds: what a program logs past this is lost, not the disk's
WORLD_PYTHON = "/rtb/.venv/bin/python"  # in the world's image
# What the robot's programs print goes to a file of Docker's that the seal's look at the container's own writes doesn't
# count, and a login's shell can write to it: held to a size, its end kept for the run's folder
ROBOT_LOG = ("--log-driver", "json-file", "--log-opt", "max-size=64m", "--log-opt", "max-file=1")
BOOT_LOOK_S = 0.5  # how often the host looks for the world's mark of the boot's end
ROOM = "room.json"  # in `out`'s machine/: what the keeper gave the trial (its `room`), its waits, its boot's time
UP_S = 30.0  # for the keeper to hear that the robots are up, and what the run came to
REMOVE_S = 600.0  # for the keeper to remove the stack's things: its queue's wait among it
HOST_LOOK_S = 1.0
CLOCK_TRIES = 3  # reads of the VM's clock against Windows', the narrowest kept
CLOCK_EXEC_S = 10.0
HOST_JOIN_S = 5.0  # the stop's wait for the thread that reads Windows' counters


def realtime_args(robot: Realtime) -> list[str]:
    """The world's `docker run` arguments for a robot whose devices process runs at a real-time priority
    (`Realtime.devices_priority`): an rtprio limit of that priority, which lets a process without CAP_SYS_NICE take
    SCHED_FIFO up to it (sched(7)), and no capability: Docker's default set has no CAP_SYS_NICE, which would let any
    root process in the world ignore the limit. Checked 23 November 2026 in the world image, as its root user with
    the default set: `--ulimit rtprio=10` lets `chrt -f 10 true` run, and rtprio=9 and 0 refuse it. Nothing for any
    other robot."""
    if not robot.devices_priority:
        return []
    return ["--ulimit", f"rtprio={robot.devices_priority}"]


@dataclass(frozen=True)
class Made:
    """No room asked for yet: nothing of the stack is on the machine."""


@dataclass(frozen=True)
class Admitted:
    """Its trial has room on the machine (`line`), nothing made yet: the seal makes its networks here."""
    line: TrialLine


@dataclass(frozen=True)
class Started:
    """Its volumes and containers asked of Docker, from the first command on; on a Windows host `host_thread` is the
    sampler of Windows' wait, started once the world's container runs (None on any other)."""
    line: TrialLine
    host_thread: threading.Thread | None


@dataclass(frozen=True)
class Stopped:
    """Its containers and volumes removed, and its trial's room let go where the trial was its own."""


_NEXT: dict[type, frozenset[type]] = {Made: frozenset({Admitted, Stopped}), Admitted: frozenset({Started, Stopped}),
                                      Started: frozenset({Stopped}), Stopped: frozenset({Stopped})}


class Stack:
    """One robot's two containers; or, with `robots` a match's sides (`("a", "b")`), one world and each side's
    robot's container and volume (the module's text). `world_args` adds to the world's `docker run`, as `robot_args`
    to each robot's, and `world_entrypoint` runs `world_argv` there. The world's /out is the host's `out`.
    `renderers` are the world's cameras', drawing `cameras` in `world` (which with the robot is what its trial's kind
    is: asks.py), on `device` where a boot before this one drew there. `line` is its trial's, where the trial is
    another's (a seal's, which has its agents' boxes in its ask and makes its own things beside the stack's): the
    stack then asks for no room and lets none go, and removes only its own things as it stops. A sealed match's
    `network` is each side's, by side (the module's text).

    Its life is `phase`, moved by `_to` against `_NEXT`: Made, then Admitted (`admit`, or `start` when no one has), then
    Started (`start`, from its first Docker command), then Stopped (`stop`, from any phase: the seal stops a stack whose
    `admit` raised, a failed `start` stops its own, and the seal's end stops it again). `admit` once admitted returns at
    once; `admit` and `start` once started or stopped are refused: a boot tried again makes a new stack. Only a stop that
    leaves Started keeps each container's log and how it ended: before it no container was made, and after it they are
    gone and their first logs kept. Every stop has the keeper remove what may be left."""

    def __init__(self, robot: Realtime | dict[str, Realtime], out: Path, world_argv: list[str], *, network: str | dict[str, str] = "none",
                 world_memory: str = "4g", world_args: list[str] | None = None, robot_args: list[str] | None = None,
                 world_entrypoint: str = WORLD_PYTHON, renderers: int = 0, robots: tuple[str, ...] = ("robot",),
                 device: str | None = None, cameras: CameraAsk | None = None, world: str | None = None,
                 line: TrialLine | None = None, place_gpu: bool = False, world_network_args: list[str] | None = None):
        # The seal owns admission for a heterogeneous stack. The world lane's homogeneous
        # stacks still take one declaration and a tuple of entity names.
        if isinstance(robot, dict):
            if not robot or line is None:
                raise ValueError("a roster stack needs robot declarations and its trial's admission")
            self.computers = dict(robot)
            robots = tuple(self.computers)
            robot = self.computers[robots[0]]
        else:
            self.computers = dict.fromkeys(robots, robot)
        networks = {r: network for r in robots} if isinstance(network, str) else dict(network)
        if sorted(networks) != sorted(robots):
            raise ValueError(f"a lone robot's stack takes one network, a match's one by side {list(robots)}: got "
                             f"{network!r}")
        self.tag = tag = uuid.uuid4().hex[:8]  # its id: in its containers' names, and of its samples in MACHINE
        self.robot, self.out, self.world_argv, self.robots = robot, Path(out), world_argv, robots
        self.networks, self.world_memory, self.world_entrypoint = networks, world_memory, world_entrypoint
        self.world_args, self.robot_args, self.renderers = world_args or [], robot_args or [], renderers
        self.world_network_args = world_network_args or ["--network", "none"]
        self.place_gpu = bool(place_gpu)
        self.device = device  # the one device that may draw its camera (None: any the setting allows)
        self.cameras, self.world = cameras, world  # what its world's camera draws and at what rate, and where
        self.given = line  # its trial's line, where the trial is its owner's
        self.world_name = f"rtb-world-{tag}"
        # each robot's, by its entity: a lone robot's as they always were, a match side's with its side's name
        end = {r: "" if r == "robot" else f"-{r}" for r in robots}
        self.robot_names = {r: f"rtb-robot-{tag}{end[r]}" for r in robots}
        self.volumes = {r: f"rtb-rt-{tag}{end[r]}" for r in robots}
        # each robot's camera's volume (`CAMERA`): the world's to write, read-only in the robot's container
        self.camera_volumes = {r: f"rtb-rt-{tag}{end[r]}-camera" for r in robots}
        self.phase: Made | Admitted | Started | Stopped = Made()
        self.boot_s: float | None = None  # how long its boot took, from its turn to the world's mark
        self._host_stop = threading.Event()  # the signal to end for the thread that reads Windows' counters (`Started.host_thread`)
        self._stopping = threading.Event()  # and the boot's watcher's

    def _to(self, new: Made | Admitted | Started | Stopped) -> None:
        if type(new) not in _NEXT[type(self.phase)]:
            raise no_move("Stack", self.phase, new)
        self.phase = new

    @property
    def line(self) -> TrialLine | None:
        """Its trial's line to the keeper, the phase's: None before `admit` and once stopped."""
        return self.phase.line if isinstance(self.phase, (Admitted, Started)) else None

    @property
    def robot_name(self) -> str:
        """A lone robot's container (the seal's, the test bed's): a match's two are `robot_names`."""
        return self.robot_names["robot"]

    @property
    def volume(self) -> str:
        return self.volumes["robot"]

    def _containers(self) -> list[str]:
        """The stack's containers: the world's, then each robot's."""
        return [self.world_name, *self.robot_names.values()]

    def _things(self) -> list[str]:
        """Everything the stack makes in Docker, by name: its containers and its volumes."""
        return [*self._containers(), *self.volumes.values(), *self.camera_volumes.values()]

    def ask(self):
        """What a stack that is its own trial asks of the keeper (asks.py): no box, since no solver's container
        stands beside a stack with no seal."""
        return ask_of(self.robot, self.robot.image, world=self.world, robots=len(self.robots),
                      renderers=self.renderers, cameras=self.cameras, device=self.device)

    def admit(self) -> Stack:
        """Wait for room on the machine, once (the module's text): `start` does it if no one has. A seal's stack has
        its seal's room already."""
        if isinstance(self.phase, Admitted):
            return self
        if not isinstance(self.phase, Made):
            raise refused("Stack", "admit", self.phase)
        self.out.mkdir(parents=True, exist_ok=True)
        clear_marks(self.out, self.robots)
        line = self.given if self.given is not None else TrialLine(self.tag, self.ask())
        self._to(Admitted(line))
        self._say_room(line)
        return self

    def _say_room(self, line: TrialLine) -> None:
        """`ROOM`, written whole: it is said twice (its room, then its boot's time), and whoever reads it between
        reads the first."""
        try:
            record.machine(self.out).mkdir(parents=True, exist_ok=True)
            written = record.machine(self.out) / f"{ROOM}.tmp"
            written.write_text(json.dumps({"keeper": line.keeper, "trial": line.trial, "kind": line.ask.kind,
                                           **line.room, "waited_s": line.waited_s,
                                           **({} if self.boot_s is None else {"boot_s": self.boot_s})}),
                               encoding="utf-8")
            os.replace(written, record.machine(self.out) / ROOM)
        except OSError:  # the run's folder moved under it (a failed boot's files set aside): nothing to say it in
            pass

    def sample(self, file: str) -> str:
        """Where in the trial's folder the keeper writes a container's samples for the stack's `file` (`ROBOT_CPU`
        in a robot's folder of `out`; an agent's, the seal's): under the stack's id, where its world looks
        (`measured`), since a trial whose boot is tried again has two stacks' samples."""
        return f"{self.tag}/{file}"

    def start(self) -> Stack:
        if not isinstance(self.phase, (Made, Admitted)):
            raise refused("Stack", "start", self.phase)
        try:  # from here a failure stops the stack: its room let go, whatever of it was made removed
            record.prepare(self.out, tuple(self.robots))  # before any of its containers, which run as root
            self.admit()
            line = self.phase.line
            began = time.monotonic()
            line.boot()  # its turn: no more boots at once than their bursts fit
            # its cameras' renderer first, started where none runs: a GPU with no room for one is the machine's,
            # before anything of the stack is made (rtb/render/start.py)
            if self.renderers:
                dev = line.device or gpus.chosen()
                drawn = place_world_args(dev) if self.place_gpu else world_args(dev)
            else:
                drawn = []
            robot_images = {name: images.ref(name) for name in images.ROBOTS}
            priority = max(self.computers.values(), key=lambda kit: kit.devices_priority)
            windows = _windows()
            if windows:
                (self.out / HOST_WAIT).write_text("", encoding="ascii")  # there: the gate expects its samples (gate.py)
                (self.out / HOST_CLOCK).unlink(missing_ok=True)
            for r in self.robots:  # the gate expects each robot's samples, and the machine's canary's lines (gate.py)
                self._out_of(r).mkdir(parents=True, exist_ok=True)  # a side's own folder of `out`, for its logs
                samples = line.folder / self.sample(self._rel(r, ROBOT_CPU))
                samples.parent.mkdir(parents=True, exist_ok=True)
                samples.touch()
            (line.folder / canary.OUT).touch()
            host_thread = threading.Thread(target=_sample_host_wait, args=(self.out / HOST_WAIT, self._host_stop),
                                           daemon=True) if windows else None
            self._to(Started(line, host_thread))
            threading.Thread(target=self._watch_boot, args=(line, began), daemon=True).start()
            for volume, size in (*((v, VOLUME_SIZE) for v in self.volumes.values()),
                                 *((v, CAMERA_VOLUME_SIZE) for v in self.camera_volumes.values())):
                docker_cli.docker("volume", "create", "--driver", "local", "--opt", "type=tmpfs", "--opt", "device=tmpfs",
                                  "--opt", f"o=size={size},mode=0755", "--label", f"{LABEL}={volume}",
                                  *line.labels(ROBOT), volume)
            # the camera's volume after the robot's, inside it: Docker mounts in the order of their targets' depth
            mounts = [a for r in self.robots for a in (
                "--mount", f"type=volume,source={self.volumes[r]},target={volume_of(r)}",
                "--mount", f"type=volume,source={self.camera_volumes[r]},target={volume_of(r)}/{CAMERA}")]
            docker_cli.run_container(
                self.world_name, "--pull", "never", "--label", f"{LABEL}={self.world_name}", *line.labels(WORLD),
                *line.cpus(WORLD), *self.world_network_args, "--memory", self.world_memory, *mounts,
                "-v", f"{self.out}:{WORLD_OUT}", "-v", f"{line.folder}:{MACHINE}:ro",
                "-e", "OMP_NUM_THREADS=1", "-e", "PYTHONPATH=/rtb", "-e", f"{STACK}={self.tag}",
                *realtime_args(priority), *self.world_args, *drawn,
                "--entrypoint", self.world_entrypoint, images.ref("world"), *self.world_argv)
            if windows:  # Windows' clock against the VM's, then its samples, each placed by it (gate.py)
                (self.out / HOST_CLOCK).write_text(json.dumps(clock_offset(self.world_name)), encoding="utf-8")
                self._host_stop.clear()
                host_thread.start()
            for r, name in self.robot_names.items():  # each at ROOT in its own container, as a lone robot's
                kit = self.computers[r]
                limits = ["--cpus", str(kit.cpus), "--memory", kit.memory, "--memory-swap", kit.memory,
                          "--pids-limit", str(kit.pids), *ROBOT_LOG]
                docker_cli.run_container(name, "--pull", "never", "--label", f"{LABEL}={name}",
                                         *line.labels(ROBOT, self.sample(self._rel(r, ROBOT_CPU))), *line.cpus(ROBOT),
                                         "--network", self.networks[r], *limits, "--user", "root",
                                         "--mount", f"type=volume,source={self.volumes[r]},target={ROOT}",
                                         "--mount", f"type=volume,source={self.camera_volumes[r]},"
                                                    f"target={ROOT}/{CAMERA},readonly",
                                         *kit.docker_args, *self.robot_args, "--entrypoint", PYTHON,
                                         robot_images[kit.image], "-I", LAUNCHER, ROOT)
        except subprocess.CalledProcessError as failed:
            self.stop()
            raise RuntimeError(f"the robot's stack did not start: {(failed.stdout or '') + (failed.stderr or '')}") from None
        except BaseException:
            self.stop()
            raise
        return self

    def _out_of(self, robot: str) -> Path:
        """A robot's own files in `out`, where the world finds them (`out_of`)."""
        return self.out / Path(out_of(robot)).relative_to(WORLD_OUT)

    def _rel(self, robot: str, file: str) -> str:
        """A robot's own `file`, as its place in `out`: a lone robot's by its name, a side's in its side's folder."""
        return (Path(out_of(robot)).relative_to(WORLD_OUT) / file).as_posix()

    def _watch_boot(self, line: TrialLine, began: float) -> None:
        """At the world's mark of the boot's end, say in `ROOM` how long the boot took from its turn; and a stack
        that is its own trial tells the keeper it is up, so its world moves to the worlds' cores and the next trial
        boots. A seal's trial is up at its world's ready line, which its seal waits for and says."""
        while not self._stopping.wait(BOOT_LOOK_S):
            if (self.out / BOOTED).exists():
                self.boot_s = round(time.monotonic() - began, 3)
                if self.given is None:
                    try:
                        line.up()
                    except (RuntimeError, OSError) as why:  # the keeper's, which the trial runs on without
                        say(f"the keeper was not told that {self.world_name}'s robots are up: {why}")
                self._say_room(line)
                return

    def what(self):
        """What the stack's run came to, for the keeper, and how long its cameras drew in each second (evidence.py's
        `what`): its seal's to tell, where the trial is its seal's."""
        return evidence.what(self.tag, [self._out_of(r) for r in self.robots])

    def world_running(self) -> bool:
        """Whether the world still runs: only Docker's definite word says it has stopped (docker_cli.py's `state`)."""
        return (seen := docker_cli.state(self.world_name)) is None or seen[0]

    def world_log(self) -> str:
        return docker_cli.logs(self.world_name)

    def login(self, script: str, *, user: str, timeout_s: float) -> subprocess.CompletedProcess:
        """`script` in a shell in the robot's container: a stand-in for a solver's login, with the layer preloaded as a login
        gets it."""
        done = subprocess.run(["docker", "exec", "-i", "--user", user, self.robot_name, "bash", "-s"], input=script.encode(),
                              capture_output=True, timeout=timeout_s)
        return subprocess.CompletedProcess(done.args, done.returncode, done.stdout.decode("utf-8", "replace"),
                                           done.stderr.decode("utf-8", "replace"))

    def wait_world(self, wait_s: float) -> int | None:
        try:
            code = docker_cli.docker("wait", self.world_name, timeout=wait_s, check=False)
        except subprocess.TimeoutExpired:
            return None
        return int(code) if code.isdigit() else None

    def end_world(self) -> None:
        """Kill the world's container, which `wait_world` then hears: what an operator's stop does
        (rtb/core/stopping.py). It raises nothing, for the stop has others to end: a world Docker doesn't kill goes as
        the stack stops."""
        try:
            docker_cli.docker("kill", self.world_name, check=False, timeout=STEP_S)
        except (OSError, subprocess.SubprocessError) as why:
            print(f"{self.world_name} was not killed: {why}", file=sys.stderr, flush=True)

    def stop_bound_s(self) -> float:
        """How long `stop` takes at the most: each Docker command of it is bounded (`STEP_S`), and so is each thing
        said to the keeper, its removing among them (`REMOVE_S`: its queue's wait and the engine's time)."""
        return HOST_JOIN_S + STEP_S * 2 * len(self._containers()) + 2 * UP_S + REMOVE_S

    def stop(self) -> None:
        """Keep each container's log and how it ended, tell the keeper what the run came to, have it remove the
        containers and the volumes, and keep what it measured of them in `out`: each step whether or not the one
        before it failed, shielded from signals as a seal's teardown is (rtb/hosts/teardown.py), `stop_bound_s` at
        the most. A stack whose trial is its own lets its room go; a seal's leaves the trial to its seal."""
        with shielded(lambda: f"the stack's containers and volumes ({self.world_name})", self.stop_bound_s):
            self._stop()

    def _stop(self) -> None:
        was = self.phase
        self._host_stop.set()
        self._stopping.set()
        if isinstance(was, Started) and was.host_thread is not None and was.host_thread.is_alive():
            was.host_thread.join(timeout=HOST_JOIN_S)  # its file closed, so a retry can move it (rtb/trial/trial.py)
        log = record.machine(self.out) / "teardown.log"
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
        except OSError:  # the run's folder moved under it: run_step says so on stderr alone
            pass
        kept = [(self.world_name, record.world(self.out) / "world.log"),
                *((name, record.robot(self.out, r) / "launcher.log") for r, name in self.robot_names.items())]
        for name, file in kept if isinstance(was, Started) else ():
            try:
                file.parent.mkdir(parents=True, exist_ok=True)
                ended = docker_cli.docker("inspect", "-f", "exit {{.State.ExitCode}}, OOMKilled {{.State.OOMKilled}}", name,
                                          check=False, timeout=STEP_S)
                file.write_text(f"{docker_cli.logs(name)}{ended}\n", encoding="utf-8")
            except (OSError, subprocess.TimeoutExpired):
                pass
        self._to(Stopped())
        if not isinstance(was, (Admitted, Started)):
            return
        line, own = was.line, self.given is None
        if own and isinstance(was, Started):
            run_step(lambda: line.ended(*self.what()), log)

        def remove() -> None:
            _, left = line.remove(None if own else self._things(), timeout_s=REMOVE_S)
            if left:
                report = f"the keeper could not remove all of the stack {self.world_name}: {'; '.join(left)}\n"
                with open(log, "a", encoding="utf-8") as f:
                    f.write(report)
                say(report)

        run_step(remove, log)
        run_step(lambda: line.keep(record.machine(self.out), self.tag), log)  # after its containers: their last lines
        if own:
            run_step(line.close, log)

    def __enter__(self) -> Stack:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def clock_offset(container: str, tries: int = CLOCK_TRIES) -> dict:
    """The VM's wall clock less this machine's (`offset_s`), from `date` in `container`, read between two reads of this
    machine's clock: the narrowest of `tries`, its `error_s` half its width. When none could be read, `offset_s` is None,
    with why, and the gate can place none of Windows' samples (gate.py)."""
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
    """Each HOST_LOOK_S until `stop`, Windows' wait for the VM's CPUs (rtb/hosts/machine/hyperv.py) as a `{"t": wall s,
    "total": ns, "max": ns, "busy": share, "others": share}` line in `path`, the VM's CPUs' busy share beside it, and
    Windows' outside the VM (`outside_vm`), recorded only: over a void's seconds it shows whether Windows' other
    work took the VM's CPUs. Counters that can't be read write nothing, and the gate says so (gate.py's
    `host_unseen`)."""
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
    """Windows' busy share outside Docker's VM: `busy`, the machine's busy share over some time, less the VM's own
    then, by a read of Hyper-V's counters over it (rtb/hosts/machine/hyperv.py): its process's share (vmmemWSL's), or
    where that couldn't be read, its CPUs' run time as a share of the machine's (the two agreed within 0.006 on 6
    November). None with no read."""
    if vm is None:
        return None
    own = vm.get("process")
    if own is None:
        own = vm["busy"] * vm["cpus"] / (os.cpu_count() or 1)
    return round(max(0.0, busy - own), 4)
