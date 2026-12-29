"""A box's share of the machine, told to its solver and stated in every record. A match's boxes have the same.

- **The guarantee** (`cpus`, `memory_gb`) is what the keeper counts for the box until its solver's boxes were measured.
  It is also the box's weight, so boxes that all want more get CPU time in proportion to it.
- **The cap** (`most_cpus`, `most_memory_gb`) is what the box may use when the machine has it to spare. The kernel kills
  a process past the memory cap: the solver's doing, and no void. One program may hold `PROGRAM_SHARE` of the cap, so a
  leaking script's next allocation fails and the agent beside it lives. A box with a GPU has no such limit: CUDA maps
  far more than it uses.
- **Its disk** (`disk_gb`) is held by the trial's watch: Docker has no quota for a container on most storage."""

from __future__ import annotations

from dataclasses import dataclass

from ..hosts import gpus
from ..keeper import room

CPUS, MEMORY_GB = 1.0, 2.0  # guaranteed
MOST_CPUS, MOST_MEMORY_GB = 4.0, 8.0  # the cap
DISK_GB = 10.0
PROGRAM_SHARE = 0.75  # of a box's memory cap, the most that one of its programs may hold
CPU_SHARES = 1024  # Docker's default weight, for one guaranteed CPU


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
        """The box's container's arguments. It keeps its guarantee when the machine is short
        (`--memory-reservation`)."""
        most = f"{round(self.most_memory_gb * 1024)}m"
        program = f"data={round(self.most_memory_gb * PROGRAM_SHARE * 2**30)}"
        last = gpus.solver_args() if self.gpu else ["--ulimit", program]
        return ["--cpus", f"{self.most_cpus:g}", "--cpu-shares", str(max(2, round(CPU_SHARES * self.cpus))),
                "--memory", most, "--memory-swap", most, "--memory-reservation", f"{round(self.memory_gb * 1024)}m",
                *last]

    @property
    def disk_bytes(self) -> int:
        return round(self.disk_gb * 2**30)

    def counted(self, login_gb: float = 0.0) -> room.Share:
        """What the keeper counts for the box. `login_gb`: what its login may write on its robot."""
        return room.Share(cpus=float(self.cpus), memory_gb=float(self.memory_gb), most_cpus=float(self.most_cpus),
                          most_memory_gb=float(self.most_memory_gb), disk_gb=float(self.disk_gb) + login_gb)

    def block(self) -> dict:
        return {"cpus": self.cpus, "memory_gb": self.memory_gb, "most_cpus": self.most_cpus,
                "most_memory_gb": self.most_memory_gb, "disk_gb": self.disk_gb, **({"gpu": True} if self.gpu else {})}

    def told(self) -> str:
        cpus = f"{self.cpus:g} CPU{'' if self.cpus == 1 else 's'}"
        more = ""
        if self.most_cpus > self.cpus or self.most_memory_gb > self.memory_gb:
            more = (f", and may use up to {self.most_cpus:g} CPUs and {self.most_memory_gb:g} GB when the machine has "
                    "them to spare" + ("" if self.gpu else f", {self.most_memory_gb * PROGRAM_SHARE:g} GB in one program"))
        return (f"Your computer has {cpus} and {self.memory_gb:g} GB of memory to itself{more}. It may hold "
                f"{self.disk_gb:g} GB of files of your own" + (", and it has the machine's GPU." if self.gpu else "."))
