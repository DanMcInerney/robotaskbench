"""The real-time host: a robot's makers' programs run unmodified on the real clock in its own container, and the world,
paced to the wall, answers their device calls and nothing else. This module is the contract, what a kit declares
(`Realtime`), and imports nothing of Linux. Beside it:
- in the robot's container, `rtdev.c`, the device layer, and `launcher.py`, PID 1;
- in the world's, `kit.py`, a kit's base; `client.py` and `world.py`, the two sides of the devices process
  (`devices.py`), over `tables.py`'s and `mailbox.py`'s memory; and `gate.py`, whether a run counts;
- on the host, `asks.py` and `evidence.py`, what a trial asks and tells the machine's keeper, and `cgsample.py` and
  `canary.py`, which the keeper runs.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..room import BootFailed  # noqa: F401 (a robot that didn't boot: part of the contract, raised by its kit)

ROOT = "/run/rtb"  # where both containers mount the volume between them; rtdev.c says the same
TABLE, DEVICE_SOCKET, CONTROL, LOGS, REFERENCE = "devices", "devices.sock", "control", "logs", "reference"  # in it
RELAY_SOCKET = f"{ROOT}/{REFERENCE}/pilot.sock"  # RTB's relay's on the robot, on an unsealed run
CONTROL_SOCKET = "sock"  # in CONTROL, gone once the launcher has met the world
LIBRARY, LAUNCHER = "/opt/rtb/realtime/rtdev.so", "/opt/rtb/realtime/launcher.py"  # in a robot's image
PYTHON = "/usr/bin/python3"  # in a robot's image
WORLD_OUT = "/out"  # in the world's container: the stack's `out` on the host
# in the world's container, read-only: its trial's folder on the machine's keeper, which writes there what it measures
MACHINE = "/machine"
STACK = "RTB_STACK"  # in the world's environment: its stack's id
BOOTED = "booted"  # in WORLD_OUT: the mark of the robot's boot's end, which lets the next trial boot
# with HOLD in its environment a world holds its ready line after the boot until the seal marks AGENT_SET in its out
HOLD, AGENT_SET = "RTB_HOLD", "agent-set"
CUT = "cut"  # in it: the time a robot's wire was cut, which the seal's cutter waits for (`cut_of`)
CUT_DONE = "cut-done"  # in it: the cutter's mark that it took the agent's link down (a side's: -<side>)
HOST_WAIT = "host_wait.jsonl"  # in it, on a Windows host: Windows' wait for the VM's CPUs, each second
HOST_CLOCK = "host_clock.json"  # in it, on a Windows host: the VM's wall clock less Windows', at the stack's start
ROBOT_CPU = "robot_cpu.jsonl"  # the robot's cgroup's wait for a CPU and its use, each second (cgsample.py)
# in it: what the gate made of the run, for the machine's keeper
JUDGED = "judged.json"


# The camera's volume, which the robot's container mounts read-only: nothing there, as root too, can change a picture,
# or fail its write by filling the robot's own volume.
CAMERA = "camera"
CAMERA_VOLUME_SIZE = "64m"  # the largest ring's, several times over
PICTURES = f"{ROOT}/{CAMERA}/pictures"


def login_env(user: str) -> dict[str, str]:
    """The environment of a login as `user` on a robot's computer, from the maker's `/home/<user>`."""
    return {"HOME": f"/home/{user}", "USER": user, "LOGNAME": user, "LANG": "C.UTF-8",
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}


def volume_of(robot: str = "robot") -> str:
    """Where the world mounts a robot's volume. The robot's own container always has it at ROOT."""
    return ROOT if robot == "robot" else f"{ROOT}-{robot}"


def out_of(robot: str = "robot") -> str:
    """Where the world finds a robot's own files in the stack's out. The stack's own are in WORLD_OUT."""
    return WORLD_OUT if robot == "robot" else f"{WORLD_OUT}/{robot}"


def measured(out: str | Path = WORLD_OUT) -> Path:
    """Where a world finds the keeper's samples for the folder `out`: in MACHINE under its stack's id, since a boot
    tried again has two stacks' there. A world no stack started has them where `out` is."""
    stack = os.environ.get(STACK)
    try:
        return Path(MACHINE, stack, Path(out).relative_to(WORLD_OUT)) if stack else Path(out)
    except ValueError:
        return Path(out)


def stall_lines() -> Path:
    """Where a world finds the machine's stall canary's lines. A world no stack started has none."""
    return Path(MACHINE if os.environ.get(STACK) else WORLD_OUT, "host_stall.jsonl")


def clear_marks(out: Path, entities: tuple[str, ...] = ()) -> None:
    """Removes the marks an earlier run left in a stack's folder, which would start the episode or cut the agent's link
    at once."""
    from ...core.case import SIDES

    suffixes = {"" if s == "robot" else f"-{s}" for s in ("robot", *SIDES, *entities)}
    for mark in (BOOTED, AGENT_SET, *(name + end for name in (CUT, CUT_DONE) for end in suffixes)):
        (out / mark).unlink(missing_ok=True)


def cut_of(robot: str = "robot") -> str:
    """The file where the world marks a robot's wire's cut, and the seal's cutter waits for it."""
    return CUT if robot == "robot" else f"{CUT}-{robot}"


def in_a_stack() -> bool:
    root = Path(ROOT)
    # a solver's task volume shares the prefix, but has no camera mount
    return os.path.ismount(ROOT) or any(os.path.ismount(path) and os.path.ismount(path / CAMERA)
                                       for path in root.parent.glob(root.name + "-*"))


@dataclass(frozen=True)
class Mailbox:
    """A bus node with a fixed frame at a high rate, answered from shared memory with the newest reply the world has
    published. A transfer of any other shape is refused."""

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
    path: str
    group: str
    device_tree_hz: int | None = None
    spi_mode: int = 0
    bits: int = 8
    file_mode: int = 0o660


@dataclass(frozen=True)
class I2c:
    path: str
    group: str
    bus_hz: int
    nack_errno: int
    chunk_bytes: int | None = None
    file_mode: int = 0o660


@dataclass(frozen=True)
class Serial:
    """A tty: a pty whose slave the launcher makes at `path` and whose master the world holds. `answers`: the first
    bytes after a program's write are the device's answer, judged against `Limits.wait_ms`. False for a device that
    streams."""

    path: str
    group: str
    file_mode: int = 0o660
    answers: bool = True


Node = Mailbox | Spi | I2c | Serial


@dataclass(frozen=True)
class Unit:
    name: str
    argv: tuple[str, ...]
    user: str
    env: dict[str, str] = field(default_factory=dict)  # over `Realtime.env`
    cwd: str | None = None
    ends: bool = False  # it should exit 0 by itself (a spawner)


@dataclass(frozen=True)
class Limits:
    """A robot's part of the gate (gate.py), calibrated from its runs at the cap."""

    lag_ms: float = 75.0  # the most the physics may be late, or the devices process go between two looks at its fds
    loop: str | None = None  # the control loop's node's path
    loop_hz: int = 0  # the fewest arrivals there in a whole second
    # how long the program waits for a tty's answer, less 2 ms for what the world's clock can't see
    wait_ms: float | None = None
    late_run: int = 0  # how many answers past it in a row are a symptom
    loop_unit: str | None = None  # the unit that makes its arrivals: a slow loop just before its death is the death's


@dataclass(frozen=True)
class Realtime:
    image: str  # one of `images.ROBOTS`
    cpus: int
    memory: str  # as Docker writes it; the swap's limit too
    nodes: tuple[Node, ...]
    units: tuple[Unit, ...]  # in start order
    env: dict[str, str] = field(default_factory=dict)  # what the units start from
    setup: str = ""  # a shell line the launcher runs once for what it adds to `env` (a ROS workspace's)
    pids: int = 2048  # Docker's default is no limit, and a login's fork loop would be everyone's on this machine
    reference_units: tuple[Unit, ...] = ()  # what a reference run adds, and a solver's never starts
    # where the login's unit leaves the agent's key, `id_ed25519`, the robot's `host_key.pub`, then `ready`
    login: str | None = None
    limits: Limits = Limits()
    # how far a reference's time may be from its baseline's, in s or as a share of it; None until calibrated from reruns
    time_band_s: float | None = None
    time_band_rel: float | None = None
    docker_args: tuple[str, ...] = ()  # more of its `docker run`, e.g. its kernel's socket buffers (`--sysctl`)
    world_cpus: float = 0.0  # what the world's container runs beside the world itself (a firmware's child)
    # units a solver reaches over the robot's network with no login, whose death on a healthy host counts against it
    scored_deaths: tuple[str, ...] = ()
    devices_priority: int = 0  # SCHED_FIFO's 1-99, for a devices process that must be woken at once; 0: the fair class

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
