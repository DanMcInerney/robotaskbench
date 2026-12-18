"""Room on the machine for one more trial: the keeper's one rule.

A trial starts when what the trials on the machine use, and what it would use, fit:

- **The CPUs, by where each part runs** (placing.py). The solvers' boxes have the CPUs they are guaranteed, whole,
  and the robots' computers what they were measured to use, from the cores that take no GPU's interrupt. The worlds
  share the fastest available cores, at least `placing.HEADROOM` times what the worlds use at their busiest. A box
  may use more than its guarantee when the machine has it, and is never promised less.
- **The rest is never fewer cores than a robot's own computer has** (`rest_floor`), nor than a trial's boot
  takes. What a robot was measured to use is its mean over a second, and its programs wake together: given one
  core for a tenth of a CPU of use, a TurtleBot3's programs waited 46 to 163 ms for it and its node died of late
  replies (a DGX Spark, 1 December 2026, a lone stack of a measured kind).
- **The target.** The worlds' and the robots' measured use together is at most the target's share (target.py) of
  the CPUs that other programs leave free. The gate moves that share, so the machine finds its own limit. A kind
  never measured here is not under it: what it is counted at is the most it may use, which must fit whole beside
  what other programs use, as a box's guarantee does, and comes off what the measured may fill. (Held to the
  target too, two robots of four CPUs each could not start together on twenty CPUs, and a suite's stacks, each of
  a kind its keeper had never seen, ran one at a time: 1 December 2026.)
- **Memory.** The trial's measured memory and its boxes' guaranteed memory, whole, fit what is free, less what the
  trials on the machine have yet to take of theirs, with `KEEP_FREE` of the machine's left over.
- **Drawing.** Reserve extra headroom for an unproven camera mix. A GPU can spend up to `MEASURED_DRAW_SHARE`
  drawing when every workload has a clean timing sample. A missed deadline still limits the whole group.
  A live camera nearing its frame period can defer new starts even when historical drawing costs fit.
- **Disk.** Docker's disk has what every box may write, and `DISK_KEEP_GB` over.

What a kind of trial uses is what trials of that kind were measured to use here, at their busiest (`Use`). A kind
never seen is counted at the most it can use (kinds.py's `unmeasured`), and is measured from its first trial.

**A trial alone on the machine starts,** whatever its kind's CPUs are counted at, unless the machine could never
hold it (`never`) or has not the memory or the disk for it now, which other programs may yet give back: no trial's
end would give it more CPUs, and a kind that has never run here could not be measured otherwise. Its robots' whole
boards are a ceiling, not a need: a match of two four-CPU robots with a four-CPU box a
side is counted at 17 CPUs before any has run, on a machine of twenty, and its robots then use a tenth of theirs.

**What a person may set** is two limits, both optional (`Limits`; README's "Settings" names them), each the
asking process's own and said with its trials: the most trials at once, counted over every trial this keeper holds;
and a share of the machine's CPUs and memory to leave free, in place of `KEEP_FREE` where it is more.

Nothing here reads a machine or asks Docker: `fits` is told what there is (`Machine`), what has room (`Held`) and
what is asked (`Ask`), and says the first thing that does not fit, in words, or None.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import placing

BOOT_CORES = 2  # the fewest cores a trial boots on: a world's start is a burst of two CPUs and more (keeper.py)
KEEP_FREE = 0.05  # of the machine's memory, left free whatever is asked
DRAW_SHARE = 0.6  # CPU or probing a new camera workload
PROBE_DRAW = DRAW_SHARE / 2  # two unknown workloads can share the initial budget
MEASURED_DRAW_SHARE = 0.75  # leave a quarter of each GPU second free even after clean measurements
MEASURED_FRAME_MARGIN = 0.05  # minimum live frame-share reserve for an already calibrated camera workload
DISK_KEEP_GB = 6.0  # on Docker's disk, beside what the boxes may write
BOX_CPU_FLOOR = 0.2  # minimum reserved CPUs per empirically measured solver box
BOX_MEM_FLOOR_GB = 0.25  # minimum reserved GiB per empirically measured solver box


@dataclass(frozen=True)
class Use:
    """What one trial of a kind uses at its busiest, measured (`trials` of them), or assumed (`trials` 0)."""

    world_cpus: float  # its world's container's
    robot_cpus: float  # its robots' containers' together
    memory_gb: float  # its world's and its robots' containers' together
    draw_s: float = 0.0  # the seconds of drawing its cameras take in each second
    boot_cpus: float = 0.0  # what its world and its robots take as it boots, at their busiest second
    box_cpus: float = 0.0  # empirically measured p95 CPUs of its solver boxes (0.0 when unmeasured -> use Share.cpus)
    box_memory_gb: float = 0.0  # empirically measured peak memory (GB) of its solver boxes (0.0 -> use Share.memory_gb)
    trials: int = 0


@dataclass(frozen=True)
class Share:
    """A box's share of the machine (the design's §5.4): what it is guaranteed, the most it may take, and what it
    may write of its own."""

    cpus: float = 1.0
    memory_gb: float = 2.0
    most_cpus: float = 4.0
    most_memory_gb: float = 8.0
    disk_gb: float = 10.0


@dataclass(frozen=True)
class Limits:
    """What a trial's owner set of the machine (the module's text): the most trials at once, or None, and the share
    of its CPUs and memory to leave free."""

    most: int | None = None
    leave: float = 0.0


@dataclass(frozen=True)
class Ask:
    """One trial, as the room counts it: its kind's name and use, its boxes' shares, what draws its cameras
    (`device`: "gpu:0", "cpu", or None with none), its owner's limits, and the CPUs its robots' computers have
    (`cores`: the largest of their boards'; 0 where no robot has a container of its own)."""

    kind: str
    use: Use
    boxes: tuple[Share, ...] = ()
    device: str | None = None
    limits: Limits = Limits()
    cores: float = 0.0
    camera_limit: int | None = None  # max camera trials sharing this device while this workload runs
    gl_scene: str | None = None  # OpenGL world and sampling, absent for Place or no camera
    draw_measured: bool = False  # latest observation included a counted camera measurement on this device
    solver: str | None = None  # solver identity scoping empirical box CPU/memory measurements


@dataclass(frozen=True)
class Held:
    """A trial that has room: what was asked for it, and what its containers hold of their memory now."""

    ask: Ask
    taken_gb: float = 0.0
    waiting: bool = False
    frame_share: float = 0.0  # recent demand on this active renderer, if known


@dataclass(frozen=True)
class Machine:
    """The machine as the keeper measured it a moment ago."""

    cores: tuple[placing.Core, ...]
    others_cpus: float  # what programs that are not the keeper's trials use of its CPUs now
    memory_gb: float  # all of it
    free_gb: float  # what is free now, the trials' own use among what is taken
    disk_free_gb: float | None = None  # on Docker's disk; None where it could not be read
    target: float = 0.5  # the share of its free CPUs that trials' measured use may fill


def box_cpus(ask: Ask) -> float:
    """Effective CPUs reserved for `ask`'s solver boxes: empirical p95 (bounded by floor and Share) when measured,
    otherwise the full guaranteed `Share.cpus`."""
    if not ask.boxes:
        return 0.0
    promised = sum(share.cpus for share in ask.boxes)
    if ask.use.box_cpus > 0.0:
        return min(promised, max(BOX_CPU_FLOOR * len(ask.boxes), ask.use.box_cpus))
    return promised


def box_memory(ask: Ask) -> float:
    """Effective memory (GB) reserved for `ask`'s solver boxes: empirical peak (bounded by floor and Share) when
    measured, otherwise the full guaranteed `Share.memory_gb`."""
    if not ask.boxes:
        return 0.0
    promised = sum(share.memory_gb for share in ask.boxes)
    if ask.use.box_memory_gb > 0.0:
        return min(promised, max(BOX_MEM_FLOOR_GB * len(ask.boxes), ask.use.box_memory_gb))
    return promised


def rest_cpus(asks: list[Ask]) -> float:
    """What the rest of the machine must have for `asks`: every box's effective CPUs and every robot's use."""
    return sum(a.use.robot_cpus for a in asks) + sum(box_cpus(a) for a in asks)


def rest_floor(asks: list[Ask]) -> float:
    """The fewest cores the rest has while `asks` have room (the module's text): what a trial boots on, and the
    largest of their robots' computers."""
    return max([BOOT_CORES, *(a.cores for a in asks)]) if asks else 0.0


def laid(asks: list[Ask], machine: Machine) -> placing.Layout:
    """Where `asks`' parts run on `machine` (placing.py)."""
    return placing.layout(machine.cores, max(rest_cpus(asks), rest_floor(asks)),
                          world_cpus=sum(a.use.world_cpus for a in asks))


def scene_wait(ask: Ask, held: list[Held]) -> str | None:
    """A cold OpenGL upload needs a quiet renderer. Only a matching user can pin a scene."""
    if not ask.device:
        return None
    streams = [h for h in held if h.ask.device == ask.device]
    # Preserve FIFO for a scene change already waiting at the keeper's door.
    if any(h.waiting and h.ask.gl_scene and h.ask.gl_scene != ask.gl_scene for h in streams):
        return f"an earlier OpenGL scene is waiting on {ask.device}"
    reserved = [h.ask.gl_scene for h in streams if not h.waiting]
    if ask.gl_scene and reserved and ask.gl_scene not in reserved:
        return f"the cold OpenGL scene {ask.gl_scene} needs a quiet renderer on {ask.device}"
    return None


def frame_need(ask: Ask) -> float:
    """Live GPU frame share to reserve before adding `ask`: full `PROBE_DRAW` unless calibrated."""
    return max(MEASURED_FRAME_MARGIN, ask.use.draw_s) if ask.draw_measured else max(PROBE_DRAW, ask.use.draw_s)


def frame_wait(ask: Ask, held: list[Held], *, pending_draw: float = 0.0) -> str | None:
    """Can another stream consume its expected share of the time left between frames?

    Live demand includes all active cameras. Unmeasured cameras (or workloads after a rate miss)
    reserve at least `PROBE_DRAW`; calibrated cameras reserve their measured draw share (with a
    `MEASURED_FRAME_MARGIN` floor) plus any concurrent camera boots already in flight on the device.
    """
    if ask.device:
        share = max((h.frame_share for h in held if h.ask.device == ask.device), default=0.)
        if share and share + pending_draw + frame_need(ask) > MEASURED_DRAW_SHARE + 1e-9:
            return f"a live camera on {ask.device} needs more time between frames before adding {ask.kind}"
    return None


def unpromised_gb(ask: Ask, held: list[Held], machine: Machine) -> float:
    """Memory still available after commitments and the free reserve."""
    promised = sum(max(0.0, memory(h.ask) - h.taken_gb) for h in held)
    return machine.free_gb - promised - _kept(ask) * machine.memory_gb


def fits(ask: Ask, held: list[Held], machine: Machine) -> str | None:
    """Why `ask` does not fit beside `held` on `machine` now, in words; None where it does (the module's text)."""
    if (why := never(ask, machine)) is not None:
        return why
    if why := scene_wait(ask, held) or frame_wait(ask, held):
        return why
    if ask.limits.most is not None and len(held) >= ask.limits.most:
        return f"{len(held)} trials have room here, and the most at once is set to {ask.limits.most}"
    asks = [*(h.ask for h in held), ask]
    if held and (why := _cpus(ask, asks, machine)) is not None:  # alone, its CPUs are the machine's to give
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


def _cpus(ask: Ask, asks: list[Ask], machine: Machine) -> str | None:
    """Why `asks`, `ask` the last of them, do not fit the machine's CPUs together, or its GPU's time; None where
    they do (`fits`)."""
    sets = laid(asks, machine)
    rest, worlds = rest_cpus(asks), sum(a.use.world_cpus for a in asks)
    if rest > len(sets.rest) + 1e-9:
        boxes = sum(share.cpus for a in asks for share in a.boxes)
        return (f"the solvers are guaranteed {boxes:g} CPUs and the robots' computers use {rest - boxes:.2f}, and "
                f"the machine has {len(sets.rest)} for them that take no GPU's interrupts")
    if worlds * placing.HEADROOM > len(sets.worlds) + 1e-9:
        return (f"the worlds would use {worlds:.2f} CPUs at their busiest and share {len(sets.worlds)}, the "
                f"{len(sets.rest)} that the solvers and the robots need left out: under {placing.HEADROOM:g} times "
                "their use")
    used = sum(a.use.world_cpus + a.use.robot_cpus for a in asks if a.use.trials)
    most = sum(a.use.world_cpus + a.use.robot_cpus for a in asks if not a.use.trials)  # never measured: whole
    cpus = len(sets.watched) + len(sets.interrupts)
    free = (1.0 - ask.limits.leave) * cpus - machine.others_cpus
    left = f", {ask.limits.leave:.0%} of the machine's left free as set" if ask.limits.leave else ""
    if most > free + 1e-9:
        return (f"trials of kinds never measured here may use {most:.2f} CPUs between them, and other programs "
                f"leave {max(0.0, free):.1f} free{left}")
    if used > machine.target * (free - most) + 1e-9:
        kept = f", {most:.2f} of them kept for trials of kinds never measured here" if most else ""
        return (f"the trials would use {used:.2f} CPUs at their busiest, past {machine.target:.0%} of the "
                f"{max(0.0, free):.1f} that other programs leave free{kept}{left}")
    return drawing(ask, asks)


def drawing(ask: Ask, asks: list[Ask]) -> str | None:
    """Why the streams, including ask, cannot run together on ask's renderer."""
    streams = [a for a in asks if a.device == ask.device] if ask.device else []
    # Admission must be independent of which stream asks last.
    for stream in streams:
        if stream.camera_limit and len(streams) > stream.camera_limit:
            return (f"a camera missed a deadline on {ask.device}. At most {stream.camera_limit} camera trials "
                    f"while drawing {stream.kind}")
    measured = bool(ask.device and ask.device.startswith("gpu:") and all(a.draw_measured for a in streams))
    budget = MEASURED_DRAW_SHARE if measured else DRAW_SHARE
    if measured and all(not a.gl_scene for a in streams):
        # Sharded GPU Filament workers run distinct worlds in parallel across processes; static admission bounds
        # per-kind single-worker saturation while live `frame_share` (per-worker + GPU util) bounds whole-GPU load.
        by_kind: dict[str, list[Ask]] = {}
        for stream in streams:
            by_kind.setdefault(stream.kind, []).append(stream)
        for kind in sorted(by_kind):
            group = by_kind[kind]
            load = sum(a.use.draw_s for a in group)
            if len(group) > 1 and load > budget + 1e-9:
                return (f"the {kind} cameras would draw for {load:.2f} s of each second on {ask.device}, "
                        f"past {budget:.0%} of it")
        return None
    drawing = sum(a.use.draw_s for a in streams)
    if len(streams) > 1 and drawing > budget + 1e-9:
        return (f"the cameras would draw for {drawing:.2f} s of each second on {ask.device}, past {budget:.0%} "
                "of it")
    return None


def memory(ask: Ask) -> float:
    """What a trial needs of the machine's memory: what its kind takes, and what its boxes need (measured or guaranteed)."""
    return ask.use.memory_gb + box_memory(ask)


def _kept(ask: Ask) -> float:
    """The share of the machine's memory left free beside `ask`: `KEEP_FREE`, or what its owner set where more."""
    return max(KEEP_FREE, ask.limits.leave)


def never(ask: Ask, machine: Machine) -> str | None:
    """Why this machine could never hold `ask`, with nothing else on it; None where it could. Such a trial is
    refused at once: waiting would change nothing. What can never fit is what it is promised whole: its solvers'
    guaranteed CPUs, with a CPU left for its world, on the CPUs that take no GPU's interrupts; and its memory, its
    kind's and its boxes', in the machine's, less what is always kept free."""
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
    """How many more trials like `ask` the machine would take now beside `held`, one after another, at the most
    `most`: what `rtb doctor` prints for each robot."""
    count, beside = 0, list(held)
    while count < most and fits(ask, beside, machine) is None:
        beside.append(Held(ask))
        count += 1
    return count
