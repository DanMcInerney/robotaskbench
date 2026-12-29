"""Room on the machine for one more trial. It starts when what the trials here use, and what it would use, fit:

- **The CPUs.** The worlds share the fastest cores, and the solvers' boxes and robots' computers the rest.
- **The target** (target.py): the share of the CPUs other programs leave free that the trials' measured use may fill. A
  kind never measured here is counted at the most it may use, which must fit whole and is not under the target.
- **Memory,** less what the others have yet to take, with `KEEP_FREE` left over.
- **Drawing.** Cameras of unknown cost share a budget of each GPU's time until they are seen to draw.
- **Disk:** what every box may write, and `DISK_KEEP_GB` over.

A trial alone on the machine starts whatever its CPUs are counted at: a new kind's count is a ceiling, not a need, and
could not be measured otherwise."""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import placing

BOOT_CORES = 2  # a world's start is a burst of two CPUs and more
KEEP_FREE = 0.05  # of the machine's memory
DRAW_SHARE = 0.6  # of each second, on the CPU or for cameras of unknown cost
# A camera of unknown cost, until it is seen to draw. Of 87 kinds measured, the median drew 0.07 and four 0.24 or more.
# At 0.3, one held up every other new camera on a machine a third busy
PROBE_DRAW = DRAW_SHARE / 4
MEASURED_DRAW_SHARE = 0.75  # of each GPU second, once every camera on it has been measured
MEASURED_FRAME_MARGIN = 0.05  # and what a measured camera takes of the others' time between frames
DISK_KEEP_GB = 6.0  # on Docker's disk, beside what the boxes may write
BOX_CPU_FLOOR = 0.2  # the least a measured box reserves
BOX_MEM_FLOOR_GB = 0.25  # the least a measured box reserves


@dataclass(frozen=True)
class Use:
    """What one trial of a kind uses at its busiest, measured (`trials` of them) or assumed (`trials` 0)."""

    world_cpus: float  # its world's container's
    robot_cpus: float  # its robots' containers' together
    memory_gb: float  # its world's and its robots' containers' together
    draw_s: float = 0.0  # the seconds of drawing its cameras take in each second
    box_cpus: float = math.inf  # its boxes' measured mean (inf: unmeasured, so the whole share)
    box_memory_gb: float = math.inf  # its boxes' measured peak (the same)
    trials: int = 0


@dataclass(frozen=True)
class Share:
    """A box's share of the machine: what it is guaranteed, the most it may take, and what it may write."""

    cpus: float = 1.0
    memory_gb: float = 2.0
    most_cpus: float = 4.0
    most_memory_gb: float = 8.0
    disk_gb: float = 10.0


@dataclass(frozen=True)
class Limits:
    """What a trial's owner lets trials take: the most at once, and the share of the CPUs and memory to leave free."""

    most: int | None = None
    leave: float = 0.0


@dataclass(frozen=True)
class Ask:
    """One trial, as the room counts it. `device` draws its cameras, and `cores` is the CPUs of its robots' largest
    computer."""

    kind: str
    use: Use
    boxes: tuple[Share, ...] = ()
    device: str | None = None
    limits: Limits = Limits()
    cores: float = 0.0
    draw_measured: bool = False  # its cameras have been seen to draw on this device
    solver: str | None = None  # whose boxes' measured use it is counted by


@dataclass(frozen=True)
class Held:
    """A trial that has room, and the memory its containers hold now."""

    ask: Ask
    taken_gb: float = 0.0
    frame_share: float = 0.0  # what its cameras take of their time between frames, if known


@dataclass(frozen=True)
class Machine:
    cores: tuple[placing.Core, ...]
    others_cpus: float  # what programs other than the keeper's trials use of its CPUs
    memory_gb: float
    free_gb: float  # free now, beside what the trials hold
    disk_free_gb: float | None = None  # on Docker's disk; None: it could not be read
    target: float = 0.5


def box_cpus(ask: Ask) -> float:
    """The CPUs counted for a trial's boxes: their measured mean, or else what they are guaranteed. They need nothing
    over it: solvers wait for their models at different times, and a box short of a core is only slower."""
    promised = sum(share.cpus for share in ask.boxes)
    return min(promised, max(BOX_CPU_FLOOR * len(ask.boxes), ask.use.box_cpus))


def box_memory(ask: Ask) -> float:
    """The memory reserved for a trial's boxes: their measured peak, or else what they are guaranteed."""
    promised = sum(share.memory_gb for share in ask.boxes)
    return min(promised, max(BOX_MEM_FLOOR_GB * len(ask.boxes), ask.use.box_memory_gb))


def rest_cpus(asks: list[Ask]) -> float:
    """What the boxes and the robots of `asks` need of the cores that are not the worlds'."""
    return sum(a.use.robot_cpus for a in asks) + sum(box_cpus(a) for a in asks)


def rest_floor(asks: list[Ask]) -> float:
    """The fewest cores the rest has: what a trial boots on, and the largest robot computer's. A robot's measured use is
    a second's mean, but its programs wake together: with one core for a tenth of a CPU of use, a TurtleBot3's waited 46
    to 163 ms for it (measured), and its node died of late replies."""
    return max([BOOT_CORES, *(a.cores for a in asks)]) if asks else 0.0


def laid(asks: list[Ask], machine: Machine) -> placing.Layout:
    return placing.layout(machine.cores, max(rest_cpus(asks), rest_floor(asks)),
                          world_cpus=sum(a.use.world_cpus for a in asks))


def running(asks: list[Ask], machine: Machine) -> placing.Layout:
    """`laid`, for trials that run: the worlds have what they need first."""
    floor = rest_floor(asks)
    return placing.layout(machine.cores, max(rest_cpus(asks), floor), world_cpus=sum(a.use.world_cpus for a in asks),
                          rest_least=floor)


def frame_need(ask: Ask) -> float:
    """The share of the time between frames to leave for a trial's cameras. A measured one draws in a process of its own
    and slows the others little."""
    return MEASURED_FRAME_MARGIN if ask.draw_measured else max(PROBE_DRAW, ask.use.draw_s)


def frame_wait(ask: Ask, held: list[Held], *, pending_draw: float = 0.0) -> str | None:
    """Why another camera would crowd a live one's time between frames. `pending_draw`: the cameras still booting."""
    if ask.device:
        share = max((h.frame_share for h in held if h.ask.device == ask.device), default=0.)
        if share and share + pending_draw + frame_need(ask) > MEASURED_DRAW_SHARE + 1e-9:
            return f"a live camera on {ask.device} needs more time between frames before adding {ask.kind}"
    return None


def unpromised_gb(ask: Ask, held: list[Held], machine: Machine) -> float:
    """The memory free now, less what the trials here have yet to take and what is kept free."""
    promised = sum(max(0.0, memory(h.ask) - h.taken_gb) for h in held)
    return machine.free_gb - promised - _kept(ask) * machine.memory_gb


def fits(ask: Ask, held: list[Held], machine: Machine) -> str | None:
    """Why `ask` does not fit beside `held` now, in words; None where it does."""
    if (why := never(ask, machine)) is not None:
        return why
    if why := frame_wait(ask, held):
        return why
    if ask.limits.most is not None and len(held) >= ask.limits.most:
        return f"{len(held)} trials have room here, and the most at once is set to {ask.limits.most}"
    asks = [*(h.ask for h in held), ask]
    if held and (why := _cpus(ask, asks, machine)) is not None:  # alone, it starts whatever its CPUs
        return why
    need, spare = memory(ask), unpromised_gb(ask, held, machine)
    if need > spare + 1e-9:
        kept = _kept(ask) * machine.memory_gb
        to_come = machine.free_gb - spare - kept
        return (f"it needs {need:.1f} GB (its solvers' {sum(s.memory_gb for s in ask.boxes):g} guaranteed among "
                f"them), and {machine.free_gb:.1f} GB is free, {to_come:.1f} of it promised to the trials that run, "
                f"with {kept:.1f} kept free")
    writes = sum(share.disk_gb for a in asks for share in a.boxes)
    if writes and machine.disk_free_gb is not None and writes + DISK_KEEP_GB > machine.disk_free_gb + 1e-9:
        return (f"the solvers may write {writes:g} GB together, and Docker's disk has {machine.disk_free_gb:.1f} GB "
                f"free, {DISK_KEEP_GB:g} of it kept")
    return None


def _filled(asks: list[Ask], machine: Machine) -> tuple[float, float, float]:
    """The CPUs that trials of measured kinds use at their busiest, the most that the others may, and those that other
    programs, and the last one's owner, leave free."""
    used = sum(a.use.world_cpus + a.use.robot_cpus for a in asks if a.use.trials)
    most = sum(a.use.world_cpus + a.use.robot_cpus for a in asks if not a.use.trials)
    return used, most, (1.0 - asks[-1].limits.leave) * sum(len(c.cpus) for c in machine.cores) - machine.others_cpus


def past_target(asks: list[Ask], machine: Machine) -> bool:
    used, most, free = _filled(asks, machine)
    return used > machine.target * (free - most) + 1e-9


def _cpus(ask: Ask, asks: list[Ask], machine: Machine) -> str | None:
    """Why `asks` do not fit the machine's CPUs, or its GPU's time. `ask` is the last of them."""
    sets = laid(asks, machine)
    rest, worlds = rest_cpus(asks), sum(a.use.world_cpus for a in asks)
    if rest > len(sets.rest) + 1e-9:
        boxes = sum(share.cpus for a in asks for share in a.boxes)
        return (f"the solvers are guaranteed {boxes:g} CPUs and the robots' computers use {rest - boxes:.2f}, and "
                f"the machine has {len(sets.rest)} for them that take no GPU's interrupts")
    if (need := placing.cores_for(worlds)) > len(sets.worlds) + 1e-9:
        return (f"the worlds would use {worlds:.2f} CPUs at their busiest and share {len(sets.worlds)}, the "
                f"{len(sets.rest)} that the solvers and the robots need left out: under the {need:.1f} they need")
    used, most, free = _filled(asks, machine)
    left = f", {ask.limits.leave:.0%} of the machine's left free as set" if ask.limits.leave else ""
    if most > free + 1e-9:
        return (f"trials of kinds never measured here may use {most:.2f} CPUs between them, and other programs "
                f"leave {max(0.0, free):.1f} free{left}")
    if past_target(asks, machine):
        kept = f", {most:.2f} of them kept for trials of kinds never measured here" if most else ""
        return (f"the trials would use {used:.2f} CPUs at their busiest, past {machine.target:.0%} of the "
                f"{max(0.0, free):.1f} that other programs leave free{kept}{left}")
    return drawing(ask, asks)


def drawing(ask: Ask, asks: list[Ask]) -> str | None:
    """Why the cameras of `asks` cannot share `ask`'s renderer."""
    streams = [a for a in asks if a.device == ask.device] if ask.device else []
    on_gpu = bool(ask.device and ask.device.startswith("gpu:"))
    measured = on_gpu and all(a.draw_measured for a in streams)
    budget = MEASURED_DRAW_SHARE if measured else DRAW_SHARE
    if on_gpu:
        # A measured camera has a process of its own, and `frame_wait` goes by what it takes.
        streams = [a for a in streams if not a.draw_measured]
    drawing = sum(a.use.draw_s for a in streams)
    if len(streams) > 1 and drawing > budget + 1e-9:
        return (f"the cameras would draw for {drawing:.2f} s of each second on {ask.device}, past {budget:.0%} "
                "of it")
    return None


def memory(ask: Ask) -> float:
    return ask.use.memory_gb + box_memory(ask)


def _kept(ask: Ask) -> float:
    """The share of the machine's memory left free beside `ask`."""
    return max(KEEP_FREE, ask.limits.leave)


def never(ask: Ask, machine: Machine) -> str | None:
    """Why this machine could never hold `ask`, even alone: waiting would change nothing. Counted are its boxes' whole
    guarantee, with a CPU for its world."""
    usable = sum(len(core.cpus) for core in machine.cores if not core.interrupts)
    boxes = sum(share.cpus for share in ask.boxes)
    if math.ceil(boxes - 1e-9) + 1 > usable:
        return (f"its solvers are guaranteed {boxes:g} CPUs, and with one for its world that is more than the "
                f"{usable} this machine has that take no GPU's interrupts")
    most = (1.0 - _kept(ask)) * machine.memory_gb
    promised_mem = ask.use.memory_gb + sum(share.memory_gb for share in ask.boxes)
    if promised_mem > most + 1e-9:
        return (f"it needs {promised_mem:.1f} GB (its solvers' {sum(s.memory_gb for s in ask.boxes):g} guaranteed "
                f"among them), and this machine has {machine.memory_gb:.1f}, {_kept(ask):.0%} of it kept free")
    return None


def holds(ask: Ask, held: list[Held], machine: Machine, most: int = 256) -> int:
    count, beside = 0, list(held)
    while count < most and fits(ask, beside, machine) is None:
        beside.append(Held(ask))
        count += 1
    return count
