"""Where a trial's parts run on the machine's CPUs, in three sets:

- **The interrupts':** the CPUs that take a GPU's interrupts. No trial runs there and the canary doesn't watch them: the
  driver holds one for 9 to 23 ms as a drawing context is made or closed, and a stall of 20 ms voids a run.
- **The rest's:** robots' computers, solvers' boxes and background work, on whole cores, the slowest first.
- **The worlds':** the fastest class alone while it has room to spare, otherwise every core left. On a Spark a world
  takes 0.41 CPU on the fast cores and 0.57 spread over all twenty.

Worlds that share few cores wait for one, so they get `HEADROOM`; on `SHARED` cores or more their busiest seconds don't
coincide and they need none. A running trial's worlds keep their cores whatever the rest comes to use: a late world
voids its trial, and a box short of a core is only slower."""

from __future__ import annotations

import math
from dataclasses import dataclass

# Measured on a DGX Spark. With none to spare on three or four cores, eight trials ran late. On ten, eight worlds waited
# 17 to 49 ms of their worst second, and the gate calls 50 starved
HEADROOM = 1.75  # the worlds' CPUs over what they use at their busiest, on few cores
SHARED = 7  # cores: with no headroom from here on, up to 26 trials at once ran clean


def cores_for(world_cpus: float) -> float:
    """How many CPUs worlds that use `world_cpus` at their busiest must have between them."""
    return max(world_cpus, min(HEADROOM * world_cpus, SHARED))


@dataclass(frozen=True)
class Core:
    """One whole core: its CPUs (two where threads share it), its class's rank, 0 the fastest, and whether a GPU's
    interrupts come in on it."""

    cpus: tuple[int, ...]
    rank: int = 0
    interrupts: bool = False


@dataclass(frozen=True)
class Layout:

    worlds: tuple[int, ...]
    rest: tuple[int, ...]
    interrupts: tuple[int, ...] = ()

    @property
    def watched(self) -> tuple[int, ...]:
        """The CPUs on which a stall could reach a trial."""
        return tuple(sorted((*self.worlds, *self.rest)))


def layout(cores: tuple[Core, ...] | list[Core], rest_cpus: float, *, world_cpus: float = 0.0,
           rest_least: float | None = None) -> Layout:
    """The three sets, where the rest needs `rest_cpus`. The worlds always keep a core. With `rest_least` the trials run
    already: the rest then gets no more than leaves the worlds `cores_for` them, but at least `rest_least`."""
    usable = sorted((core for core in cores if not core.interrupts), key=lambda core: (-core.rank, core.cpus))
    if rest_least is not None:
        rest_cpus = min(rest_cpus, max(rest_least, len(_cpus(usable)) - math.ceil(cores_for(world_cpus) - 1e-9)))
    want, rest, taken = max(1, math.ceil(rest_cpus - 1e-9)), [], 0
    for core in usable[:-1] if len(usable) > 1 else usable:  # the fastest core is always the worlds'
        if taken >= want:
            break
        rest.append(core)
        taken += len(core.cpus)
    worlds = [core for core in usable if core not in rest] or usable  # one core in all serves both
    if world_cpus > 0 and worlds:
        # A world and its firmware wake each other every ms, and drift behind when they move to a slower core. They need
        # two cores for it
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
