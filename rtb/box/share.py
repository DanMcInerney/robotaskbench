"""A box's share of the machine: what its solver is guaranteed, and the most it may take.

- **The guarantee** (`cpus`, `memory_gb`: 1 CPU and 2 GiB unless a run says otherwise) is what the machine's keeper
  counts for the box (rtb/keeper/room.py): no trial starts unless every box's guarantee fits beside the robots and the
  worlds. On the cores the boxes share, a box's weight is its guaranteed CPUs (`--cpu-shares`), so boxes that all want
  more than there is get CPU time in proportion to what each was promised.
- **The cap** (`most_cpus`, `most_memory_gb`: 4 CPUs and 8 GiB, or the guarantee where that is more) is what the box
  may use when the machine has it to spare (`--cpus`, `--memory` with no swap beside it). A solver past its memory
  cap has a process killed by the kernel, as on a computer of that size; that is its own doing and no void.
- **Its disk** (`disk_gb`) is what it may write of its own, `/work` among it, which the trial's watch holds: Docker
  has no quota for one container on the storage most machines use.
- **`gpu`:** the machine's GPUs too, for a solver that runs a model of its own, shared with whatever else draws on
  them. None by default.

A solver is told its share in its first task (`told`), and every record states it (`block`) beside what the box used
each second. In a match both boxes have one share: a side with more would have an edge that is not its solver's.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..hosts import docker_cli, gpus
from ..keeper import room

CPUS, MEMORY_GB = 1.0, 2.0  # guaranteed
MOST_CPUS, MOST_MEMORY_GB = 4.0, 8.0  # the cap
DISK_GB = 10.0
CPU_SHARES = 1024  # Docker's weight for one guaranteed CPU: its default for a container


@dataclass(frozen=True)
class Share:
    cpus: float = CPUS
    memory_gb: float = MEMORY_GB
    most_cpus: float | None = None  # None: MOST_CPUS, or `cpus` where that is more
    most_memory_gb: float | None = None  # None: MOST_MEMORY_GB, or `memory_gb` where that is more
    disk_gb: float = DISK_GB
    gpu: bool = False

    def __post_init__(self) -> None:
        for name, least in (("most_cpus", max(MOST_CPUS, self._number("cpus"))),
                            ("most_memory_gb", max(MOST_MEMORY_GB, self._number("memory_gb")))):
            if getattr(self, name) is None:
                object.__setattr__(self, name, least)
        for name in ("most_cpus", "most_memory_gb", "disk_gb"):
            self._number(name)
        if self.most_cpus < self.cpus or self.most_memory_gb < self.memory_gb:
            raise ValueError(f"a box's cap is no less than its guarantee: {self}")
        if not isinstance(self.gpu, bool):
            raise ValueError(f"a box's gpu is true or false: {self}")

    def _number(self, name: str) -> float:
        value = getattr(self, name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not value > 0:
            raise ValueError(f"a box's {name} is a positive number: {self}")
        return value

    def docker_args(self) -> list[str]:
        """The box's container's: its cap, its weight among the boxes, and the memory it keeps when the machine is
        short (`--memory-reservation`, the guarantee)."""
        most = f"{round(self.most_memory_gb * 1024)}m"
        gpu = gpus.solver_args(docker_cli.docker_on_wsl2()) if self.gpu else []
        return ["--cpus", f"{self.most_cpus:g}", "--cpu-shares", str(max(2, round(CPU_SHARES * self.cpus))),
                "--memory", most, "--memory-swap", most, "--memory-reservation", f"{round(self.memory_gb * 1024)}m",
                *gpu]

    @property
    def disk_bytes(self) -> int:
        return round(self.disk_gb * 2**30)

    def counted(self, login_gb: float = 0.0) -> room.Share:
        """What the keeper counts for the box: its guarantee, its cap, and its writes, a login's on its robot
        (`login_gb`) with them."""
        return room.Share(cpus=float(self.cpus), memory_gb=float(self.memory_gb), most_cpus=float(self.most_cpus),
                          most_memory_gb=float(self.most_memory_gb), disk_gb=float(self.disk_gb) + login_gb)

    def block(self) -> dict:
        """As a record states it."""
        return {"cpus": self.cpus, "memory_gb": self.memory_gb, "most_cpus": self.most_cpus,
                "most_memory_gb": self.most_memory_gb, "disk_gb": self.disk_gb, **({"gpu": True} if self.gpu else {})}

    def told(self) -> str:
        """What a solver is told of its computer."""
        cpus = f"{self.cpus:g} CPU{'' if self.cpus == 1 else 's'}"
        more = ""
        if self.most_cpus > self.cpus or self.most_memory_gb > self.memory_gb:
            more = (f", and may use up to {self.most_cpus:g} CPUs and {self.most_memory_gb:g} GB when the machine has "
                    "them to spare")
        return (f"Your computer has {cpus} and {self.memory_gb:g} GB of memory to itself{more}. It may hold "
                f"{self.disk_gb:g} GB of files of your own" + (", and it has the machine's GPU." if self.gpu else "."))
