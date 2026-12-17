"""The real-time host: the makers' programs run unmodified on the real clock in the robot's
own container, and the world, paced to the wall, answers their device calls and nothing else.

This module is the contract, what a kit declares (`Realtime`), and imports nothing of Linux, so a host's code can read it
anywhere. Beside it:
- `rtdev.c`, the device layer in the robot's container;
- `launcher.py`, PID 1 there, the standard library only;
- `world.py`, the devices process's `Host`, in the world's container;
- `tables.py`, the memory the world's two processes share, and `devices.py`, the devices process that answers the robot's device
  calls from it (a `Host` of its own); `client.py`, the physics process's `HostClient` of that process, and `mailbox.py`, the
  memory of a robot's mailboxes, which that client keeps;
- `rtb/trial/stack.py`, the two containers on the host, for a test with no episode, the world lane's and the seal's;
- `asks.py`, what a trial asks the machine's keeper for (rtb/keeper/), which gives a stack its room, its boot's
  turn and its CPUs, measures it and removes what it made; `evidence.py`, what its run tells the keeper;
- `lane.py`, the world lane: an episode, a match or any call in a container or stack of its own, a void one again;
- `cgsample.py`, the sampler of a container's cgroup, which the keeper runs for each, the standard library only;
- `kit.py`, the base of a kit's adapter and wire, which an episode runs (`python -m rtb.trial`, and `rtb/trial/trial.py`'s `Seal`);
- `gate.py`, whether a run counts, from the world's own view, and on a Windows host the VM's wait for Windows' CPUs.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ...core.ending import BootFailed  # noqa: F401 (a robot that didn't boot: part of the contract, raised by its kit)

ROOT = "/run/rtb"  # where both containers mount the volume between them; rtdev.c says the same
TABLE, DEVICE_SOCKET, CONTROL, LOGS, REFERENCE = "devices", "devices.sock", "control", "logs", "reference"  # in it
CONTROL_SOCKET = "sock"  # in CONTROL, gone once the launcher has met the world
LIBRARY, LAUNCHER = "/opt/rtb/realtime/rtdev.so", "/opt/rtb/realtime/launcher.py"  # in a robot's image
PYTHON = "/usr/bin/python3"  # in a robot's image
WORLD_OUT = "/out"  # in the world's container: the stack's `out` on the host
# In the world's container, read-only: its trial's folder on the machine's keeper, where the keeper writes what it
# measures of the trial (rtb/keeper/measuring.py): the machine's stall canary's lines, and under each stack's id the
# samples of the containers beside its world (`measured`)
MACHINE = "/machine"
STACK = "RTB_STACK"  # in the world's environment: its stack's id (rtb/trial/stack.py)
BOOTED = "booted"  # in it: the world's mark of its robot's boot's end, which lets the next trial boot (rtb/trial/stack.py)
# The seal's setup in the boot (rtb/trial/trial.py): a world with HOLD in its environment holds its ready line after the boot,
# the robot running on, until the seal marks AGENT_SET in its out (kit.py)
HOLD, AGENT_SET = "RTB_HOLD", "agent-set"
CUT = "cut"  # in it: the time a robot's wire was cut, which the seal's cutter waits for (`cut_of`)
CUT_DONE = "cut-done"  # in it: the cutter's mark that it took the agent's link down (rtb/trial/trial.py; a side's: -<side>)
HOST_WAIT = "host_wait.jsonl"  # in it, on a Windows host: Windows' wait for the VM's CPUs, each second (rtb/trial/stack.py, gate.py)
HOST_CLOCK = "host_clock.json"  # in it, on a Windows host: the VM's wall clock less Windows', at the stack's start
# The robot's cgroup's wait for a CPU and its use, each second (cgsample.py): the keeper's sampler's, which the world
# reads as it runs (`measured`) and the stack copies into `out` as it stops
ROBOT_CPU = "robot_cpu.jsonl"
# in it: the world's word on the robot's run, what the gate made of it among it, which the stack's stop tells the
# machine's keeper (evidence.py)
JUDGED = "judged.json"


# The camera's volume (rtb/trial/stack.py's `Stack`): a second tmpfs volume a robot, at CAMERA in the robot's volume in both
# containers, which the world writes and the robot's container mounts read-only. A camera's pictures cross in it
# (rtb/kits/picture_ring.py), so nothing a program or a login in the robot's container does, as root too, can make the
# world's write of a picture fail or change what it wrote: it cannot write there, and filling the robot's own volume
# takes no room from this one. PICTURES is the ring's place in it, as the robot's container has it.
CAMERA = "camera"
CAMERA_VOLUME_SIZE = "64m"  # the largest ring's, the Pupper's 13.3 MB, several times over
PICTURES = f"{ROOT}/{CAMERA}/pictures"


def volume_of(robot: str = "robot") -> str:
    """Where the world mounts a robot's volume: a lone robot's at ROOT, as its own container does, and each side's of a
    match, two robots against one world (rtb/trial/stack.py's `Stack` of `robots` a and b), at ROOT-<side>. A robot's own
    container mounts its volume at ROOT whatever its side, so its programs and the launcher are as they always are."""
    return ROOT if robot == "robot" else f"{ROOT}-{robot}"


def out_of(robot: str = "robot") -> str:
    """Where the world finds a robot's own files in the stack's out (`ROBOT_CPU`): a lone robot's in WORLD_OUT, each side's
    of a match in a folder of its side's name there. The stack's own (`BOOTED`, `AGENT_SET`, a Windows host's samples) are
    the world's, in WORLD_OUT."""
    return WORLD_OUT if robot == "robot" else f"{WORLD_OUT}/{robot}"


def measured(out: str | Path = WORLD_OUT) -> Path:
    """Where a world finds the samples the machine's keeper takes for the folder `out` of its stack's out (a robot's
    own: `out_of`): in MACHINE under its stack's id, STACK, since a trial whose boot is tried again has two stacks'
    there. A world no stack started (a test's, in its own process) has them where `out` is."""
    stack = os.environ.get(STACK)
    try:
        return Path(MACHINE, stack, Path(out).relative_to(WORLD_OUT)) if stack else Path(out)
    except ValueError:
        return Path(out)


def stall_lines() -> Path:
    """Where a world finds the machine's stall canary's lines (canary.py's `OUT`): its trial's, in MACHINE; a
    world's that no stack started, in WORLD_OUT, where there are none."""
    return Path(MACHINE if os.environ.get(STACK) else WORLD_OUT, "host_stall.jsonl")


def clear_marks(out: Path, entities: tuple[str, ...] = ()) -> None:
    """The marks an earlier run left in a stack's folder `out`, gone as a stack is admitted to it (rtb/trial/stack.py's
    `Stack.admit`): BOOTED, AGENT_SET, and a lone robot's and each match side's CUT and CUT_DONE. Which marks are there
    is where a run stands, so each left behind would be taken for this run's: with an earlier `agent-set` the world
    skips its hold, and its ready line and episode come while the seal is still shaping the link and handing over the
    login's keys (`python -m rtb.trial --run-dir DIR` twice, which uses the folder again); with an earlier `cut` the cutter
    takes the agent's link down as it starts. Until 30 November 2026 only BOOTED was cleared, and the others by no
    one."""
    from ...core.case import SIDES

    suffixes = {"" if s == "robot" else f"-{s}" for s in ("robot", *SIDES, *entities)}
    for mark in (BOOTED, AGENT_SET, *(name + end for name in (CUT, CUT_DONE) for end in suffixes)):
        (out / mark).unlink(missing_ok=True)


def cut_of(robot: str = "robot") -> str:
    """The file in the run's folder where the world marks a robot's wire's cut (kit.py's `RealtimeWire.cut`) and the
    seal's cutter of that robot's agent waits for it (rtb/trial/trial.py): a lone robot's CUT, a match side's CUT-<side>."""
    return CUT if robot == "robot" else f"{CUT}-{robot}"


def in_a_stack() -> bool:
    """Whether the world has a robot device volume, including a named roster participant's."""
    root = Path(ROOT)
    # A solver's task volume shares the prefix, but has no camera mount.
    return os.path.ismount(ROOT) or any(os.path.ismount(path) and os.path.ismount(path / CAMERA)
                                       for path in root.parent.glob(root.name + "-*"))


@dataclass(frozen=True)
class Mailbox:
    """A bus node with a fixed frame at a high rate, answered from shared memory, never waiting on the world: the newest of
    the replies the world publishes each step, and the command left in a slot. A transfer of any other shape is refused."""

    path: str
    group: str
    frame: int  # bytes
    hold_ns: int  # a frame's time on the wire
    hz: int
    spi_mode: int = 0
    bits: int = 8
    file_mode: int = 0o660


@dataclass(frozen=True)
class Spi:
    """A spidev node whose transfers go to the chip's model and back (`links.SpiDevice`). `device_tree_hz` as `SpiLink`'s."""

    path: str
    group: str
    device_tree_hz: int | None = None
    spi_mode: int = 0
    bits: int = 8
    file_mode: int = 0o660


@dataclass(frozen=True)
class I2c:
    """An i2c-dev node whose transactions go to the chips' models and back (`links.I2cDevice`, by address), with its adapter's
    figures as `I2cLink`'s. A bus with no device on it NACKs every address."""

    path: str
    group: str
    bus_hz: int
    nack_errno: int
    chunk_bytes: int | None = None
    file_mode: int = 0o660


@dataclass(frozen=True)
class Serial:
    """A tty: a real pty, whose slave the launcher makes at `path` as a symlink, and whose master the world holds. The kernel
    does everything a program asks of it, so the layer isn't involved. `answers` says it is a request/answer bus, whose first
    bytes after a write of the program's are the device's answer to it, which the host judges against `Limits.wait_ms`
    (world.py's `_judge`); False for a tty whose device streams, a lidar's, whose bytes come when the world's physics has
    them, not when a write asks."""

    path: str
    group: str
    file_mode: int = 0o660
    answers: bool = True


Node = Mailbox | Spi | I2c | Serial


@dataclass(frozen=True)
class Unit:
    """A program, as the robot's service starts it: `env` over `Realtime`'s environment. `ends` says it should exit 0 by itself
    (a spawner)."""

    name: str
    argv: tuple[str, ...]
    user: str
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    ends: bool = False


@dataclass(frozen=True)
class Limits:
    """A robot's part of the gate (the design's §5, `gate.py`), calibrated from its runs at the cap. The world's lag, in any
    whole second from the ready line on, at the most (the physics', and the devices process's own, between two looks at its
    fds); the control loop's node and its arrivals by the world's count in each of those seconds, at the least; and for a tty,
    how long an answer may take, from its request's arrival at the world to the write of its first bytes, before the robot's
    program has given up waiting for it (the program's own timeout less 2 ms for what the world's clock can't see), of which
    the world's part is judged and the device's own time not, and how many answers past that in a row are a symptom. `loop_unit` names
    the unit whose program makes the loop's arrivals, where one does: a slow loop shortly before its death is the death's
    (gate.py)."""

    lag_ms: float = 75.0
    loop: str | None = None  # a node's path
    loop_hz: int = 0
    wait_ms: float | None = None
    late_run: int = 0
    loop_unit: str | None = None  # a unit's name


@dataclass(frozen=True)
class Realtime:
    """What a kit declares (the design's §2): the robot's image, one of `images.ROBOTS`; its board's limits (`cpus`, and
    `memory` as Docker writes it, which is the swap's limit too); its bus nodes; its programs in start order; the environment
    they start from, `env`, and `setup`, a shell line the launcher runs once for what it adds (a ROS workspace's); `pids`, the
    container's limit on processes and threads, since Docker's default is none and a login's fork loop is everyone's on this
    machine; `reference_units`, what a reference run adds and a solver's never starts (the design's §2); and `login`, for a robot
    with one, the directory where its login's unit leaves the agent's key, `id_ed25519`, and the robot's own public key,
    `host_key.pub`, then `ready`: the seal gives the agent both, as the robot's owner has them; `limits`, its gate's;
    `time_band_s`, how far a reference run's time to success may be from its baseline's (`rtb dev baseline`), since a run on the
    wall's clock doesn't repeat as a lockstep one does: calibrated from the robot's reruns, and None until it is, which no
    baseline comparison takes (rtb/testing/baselines.py); `time_band_rel` instead, for a robot whose reruns spread with
    the time it walks, that share of the baseline's own time for the seed (the Microduck's); `docker_args`, more of the robot's `docker run` (the Microduck's
    socket buffers); `world_cpus`, what the world's container runs beside its own step thread and bridge, which the
    stack's trial asks for with its world (the TurtleBot3's firmware child); and `scored_deaths`, on a robot with
    no login, the programs a solver reaches all the same, over the robot's network, whose death on a healthy host counts
    against the solver as a login's would; and
    `devices_priority`, for a robot whose
    devices process must be woken at once, the SCHED_FIFO priority it and what it starts (a firmware's child) run at, for
    which the world's container is given that rtprio limit (rtb/trial/stack.py), and 0 for the fair class, as
    every other robot's (the Burger's: its kit's text); a robot with a login may not declare one (`__post_init__`)."""

    image: str
    cpus: int
    memory: str
    nodes: tuple[Node, ...]
    units: tuple[Unit, ...]
    env: dict[str, str] = field(default_factory=dict)
    setup: str = ""
    pids: int = 2048
    reference_units: tuple[Unit, ...] = ()
    login: str | None = None
    limits: Limits = Limits()
    time_band_s: float | None = None  # a reference's time against its baseline's, either way (s)
    time_band_rel: float | None = None  # or the share of the baseline's time, either way (a fraction); one of the two is set
    docker_args: tuple[str, ...] = ()  # e.g. its kernel's socket buffers (`--sysctl`)
    world_cpus: float = 0.0  # beside a world's own CPU (rtb/keeper/kinds.py's WORLD_CPUS), in the world's container
    scored_deaths: tuple[str, ...] = ()  # units' names
    devices_priority: int = 0  # SCHED_FIFO's 1-99; 0: the fair class

    def __post_init__(self) -> None:
        if not 0 <= self.devices_priority <= 99:
            raise ValueError(f"devices_priority {self.devices_priority}: SCHED_FIFO's priorities are 1 to 99, 0 the fair class")
        if self.devices_priority and self.login is not None:
            raise ValueError(f"a robot with a login ({self.login}) may not declare devices_priority "
                             f"{self.devices_priority}: the devices process serves its ttys with no budget but their "
                             "wires' (world.py's `AHEAD_NS`), so a login's flood of a tty would run at SCHED_FIFO")

    def table(self) -> str:
        """The device layer's table (rtdev.c), for every node but a tty's, which has no part in it."""
        rows = [f"cpus {self.cpus}"]
        for n in self.nodes:
            if isinstance(n, Mailbox):
                rows.append(f"node {n.path} mailbox {n.frame} {n.hold_ns} {n.hz} {n.spi_mode} {n.bits}")
            elif isinstance(n, Spi):
                rows.append(f"node {n.path} spi 0 0 {n.device_tree_hz or 0} {n.spi_mode} {n.bits}")
            elif isinstance(n, I2c):
                rows.append(f"node {n.path} i2c 0 0 {n.bus_hz} 0 8")
        return "\n".join(rows) + "\n"

    def to_json(self) -> dict:
        return {**asdict(self), "nodes": [{"kind": type(n).__name__, **asdict(n)} for n in self.nodes]}

    @classmethod
    def from_json(cls, d: dict) -> Realtime:
        kinds = {k.__name__: k for k in (Mailbox, Spi, I2c, Serial)}
        nodes = tuple(kinds[n["kind"]](**{k: v for k, v in n.items() if k != "kind"}) for n in d["nodes"])
        def units(rows: list[dict]) -> tuple[Unit, ...]:
            return tuple(Unit(**{**u, "argv": tuple(u["argv"])}) for u in rows)

        return cls(**{**d, "nodes": nodes, "units": units(d["units"]), "reference_units": units(d["reference_units"]),
                      "limits": Limits(**d.get("limits", {})), "docker_args": tuple(d.get("docker_args", ()))})
