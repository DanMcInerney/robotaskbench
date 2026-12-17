"""Where a trial's parts run on the machine's CPUs.

Every CPU is in one of three sets:

- **The interrupts':** the CPUs that take a GPU's interrupts. Nothing of a trial runs there, and the stall canary
  does not watch them: the GPU's driver holds such a CPU for 9 to 19 ms whenever any trial makes or closes its drawing
  context, and once for 22.7 ms, past the 20 ms at which a canary voids a run.
- **The rest's:** the robots' computers, the solvers' boxes and background work. As many CPUs as the boxes are
  guaranteed and the robots use, whole, taken from the slowest cores, and never fewer than a robot's own computer
  has (room.py's `rest_floor`).
- **The worlds':** the fastest class alone if it has room for the worlds with headroom, otherwise all the cores
  left over. Spare slower cores go to the rest. On a Spark's ten fast cores a world's container
  took 0.41 CPU where it took 0.57 spread over all twenty.

Worlds that share cores wait for one. Eight on ten cores waited 17 to 49 ms of their worst second and twelve 46,
against the 50 the gate calls starved, and no world was late for it; eight on six waited 152 ms (the same rounds). So
the worlds' set must be `HEADROOM` times what they use at their busiest, which is what room.py asks before a trial
starts: 1.75 is twelve worlds on ten cores, the fullest set that was measured to hold.

`layout` works the sets out from the machine's cores and what the rest needs now. It is a value: who moves which
container to it is the keeper's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

HEADROOM = 1.75  # the worlds' CPUs over what they use at their busiest, at the least (the module's text)


@dataclass(frozen=True)
class Core:
    """One whole core: its CPUs (two where threads share it), its class's rank, 0 the fastest, and whether one of
    its CPUs takes a GPU's interrupts."""

    cpus: tuple[int, ...]
    rank: int = 0
    interrupts: bool = False


@dataclass(frozen=True)
class Layout:
    """The machine's three sets of CPUs (the module's text)."""

    worlds: tuple[int, ...]
    rest: tuple[int, ...]
    interrupts: tuple[int, ...] = ()

    @property
    def watched(self) -> tuple[int, ...]:
        """The CPUs a stall could reach a trial on: all but the interrupts'."""
        return tuple(sorted((*self.worlds, *self.rest)))


def layout(cores: tuple[Core, ...] | list[Core], rest_cpus: float, *, world_cpus: float = 0.0) -> Layout:
    """The sets where the rest needs `rest_cpus` CPUs (the module's text): the rest has whole cores for that, the
    slowest first and one at the least. The worlds always keep at least one usable core, even for an oversized
    request from the rest (room.py)."""
    usable = sorted((core for core in cores if not core.interrupts), key=lambda core: (-core.rank, core.cpus))
    want, rest, taken = max(1, math.ceil(rest_cpus - 1e-9)), [], 0
    for core in usable[:-1] if len(usable) > 1 else usable:  # the fastest core is the worlds', whatever the rest asks
        if taken >= want:
            break
        rest.append(core)
        taken += len(core.cpus)
    worlds = [core for core in usable if core not in rest] or usable  # one core in all: both sets are it
    if world_cpus > 0 and worlds:
        # A world and its firmware wake one another every ms. Migrating to slower cores can make them
        # drift behind even with idle fast cores. Keep at least two physical cores for that exchange.
        fast = [core for core in worlds if core.rank == worlds[-1].rank]
        if len(fast) >= 2 and world_cpus * HEADROOM <= len(_cpus(fast)) + 1e-9:
            rest.extend(core for core in worlds if core.rank != worlds[-1].rank)
            worlds = fast
    return Layout(_cpus(worlds), _cpus(rest), _cpus(core for core in cores if core.interrupts))


def _cpus(cores) -> tuple[int, ...]:
    return tuple(sorted(cpu for core in cores for cpu in core.cpus))


def text(cpus: tuple[int, ...] | list[int]) -> str:
    """CPUs as Docker's `CpusetCpus` takes them: "5-9,15"."""
    runs: list[list[int]] = []
    for cpu in sorted(set(cpus)):
        if runs and runs[-1][1] == cpu - 1:
            runs[-1][1] = cpu
        else:
            runs.append([cpu, cpu])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)
