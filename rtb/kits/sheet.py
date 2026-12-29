"""A robot kit's datasheet: what the real product is, senses and accepts, as its maker documents it. It checks every
command an agent sends and writes what the agent is told of the robot.

Every number carries its evidence: V = the maker's page, docs or source, read; A = third-party or search only; M =
memory, or RTB's assumption where the maker publishes nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


REQUIRED = object()  # an Arg's default: the command is refused without it
LEVELS = ("velocity", "move", "action", "joint", "autonomy", "system")


@dataclass(frozen=True)
class Arg:
    name: str
    type: str = "float"  # float | int | bool | str
    unit: str = ""
    lo: float | None = None
    hi: float | None = None
    default: Any = REQUIRED
    choices: tuple = ()
    clamp: bool = False  # out of range is clipped, as the product does, not refused
    doc: str = ""

    def describe(self) -> str:
        head = self.name + (f" ({self.unit})" if self.unit else "")
        bits = []
        if self.choices:
            bits.append("one of " + "|".join(map(str, self.choices)))
        elif self.lo is not None or self.hi is not None:
            bits.append(f"{_num(self.lo)}..{_num(self.hi)}" + (" (clipped)" if self.clamp else ""))
        if self.default is REQUIRED:
            bits.append("required")
        elif self.default is not None:
            bits.append(f"default {self.default}")
        text = head + (": " + ", ".join(bits) if bits else "")
        return text + (f" - {self.doc}" if self.doc else "")


@dataclass(frozen=True)
class Command:
    name: str
    level: str
    args: tuple[Arg, ...] = ()
    doc: str = ""
    emulated: bool = True  # False: the product has it and RTB doesn't, so it is refused
    ev: str = "V"

    @property
    def handler(self) -> str:
        """The kit's method that runs it: `battery?` is `on_battery_q`."""
        return "on_" + self.name.replace("?", "_q")

    def signature(self) -> str:
        return f"{self.name} {{{', '.join(a.name + ('?' if a.default is not REQUIRED else '') for a in self.args)}}}"


@dataclass(frozen=True)
class Sensor:
    name: str
    kind: str
    spec: str  # what the maker's sheet says
    rate_hz: float | None = None
    emulation: str = ""  # how RTB produces it, noise included
    ev: str = "V"


@dataclass(frozen=True)
class StateField:
    """What the robot reports of itself on its own link."""
    name: str
    doc: str
    unit: str = ""
    rate_hz: float | None = None


@dataclass(frozen=True)
class Camera:
    """A camera on body `link` (x forward, z up). All are drawn with the first, at its `latency_s` and `hz`.
    The field and size are of the picture as the agent gets it."""
    name: str
    real: str  # the maker's stream
    fovy_deg: float  # vertical
    link: str
    pos: tuple[float, float, float]
    pitch_deg: float = 0.0  # negative looks down
    width: int = 640
    height: int = 480
    ev: str = "V"
    latency_s: float = 0.0  # how old a frame is when the agent can first read it
    model_camera: str = ""  # an MJCF `<camera>` of the body's model, posed as the model has it, instead of a mount
    rotate: int = 0  # degrees clockwise, as the product's driver turns the picture its sensor sees
    hz: float | None = None  # the product's own rate, in every case; None: the case's
    depth_m: tuple[float, float] | None = None  # its depth's range, where the case turns it on
    # at the start, if a person could measure it: m ahead of the robot's middle, m over the floor, degrees down
    stands: tuple[float, float, float] | None = None

    def size(self, option: dict) -> tuple[int, int]:
        """The picture's size by a case's `option`. One of another shape keeps its number of pixels in this one's."""
        w, h = int(option.get("width", self.width)), int(option.get("height", self.height))
        if w * self.height != h * self.width:
            rows = math.sqrt(w * h * self.height / self.width)
            w, h = round(rows * self.width / self.height), round(rows)
        return w, h

    def drawn(self) -> str:
        """What a person would find by measuring and calibrating it."""
        focal = self.height / 2 / math.tan(math.radians(self.fovy_deg) / 2)
        across = math.degrees(2 * math.atan(self.width / 2 / focal))
        where = ""
        if self.stands is not None:
            ahead, up, down = self.stands
            where = (f"it stands {ahead:.2f} m ahead of the robot's middle and {up:.2f} m over the floor as the robot starts, looking "
                     + (f"{down:.0f} degrees below level; " if down else "level; "))
        return (f"; {where}its lens here has no distortion and sees {across:.0f} x {round(self.fovy_deg, 1):g} degrees, a focal length of "
                f"{focal / self.width:.3f} times a picture's width")


@dataclass(frozen=True)
class Pace:
    """How long this body's scripted reference takes over a way, fitted from its recorded runs (tests/baselines/). It
    sets the time limit of a task with no recorded run (rtb/core/estimate.py), and no agent is told it."""

    start_s: float  # setting off, the first turn, the check's hold
    speed_mps: float
    dock_s: float = 0.0  # a Dock's extra: a flyer's landing
    leg_s: float = 0.0  # each straight leg's after the first: it stops at a waypoint and turns
    find_s: float = 0.0  # a Find's extra: it stops beside its thing, or descends to it
    # so that no recorded task took longer than its estimate (`rtb dev pace`)
    margin: float = 1.0


@dataclass(frozen=True)
class Sheet:
    id: str  # the robot's name in cases
    product: str
    maker: str
    category: str
    price: str
    sold: str
    interface: str  # SDK, transport, licence, local or cloud
    body: str
    pose: str  # what position it reports, in which frame, from where
    capabilities: frozenset[str]
    commands: tuple[Command, ...]
    sensors: tuple[Sensor, ...]
    state: tuple[StateField, ...] = ()
    cameras: tuple[Camera, ...] = ()
    notes: tuple[str, ...] = ()  # where the emulation differs from the product
    sources: tuple[str, ...] = ()
    pace: Pace | None = None  # None: a task with no recorded run keeps its case's `limit_s`
    by_name: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "by_name", {c.name: c for c in self.commands})
        bad = [c.name for c in self.commands if c.level not in LEVELS]
        if bad:
            raise ValueError(f"{self.id}: commands with an unknown level: {bad}; levels are {LEVELS}")
        if len(self.by_name) != len(self.commands):
            raise ValueError(f"{self.id}: two commands share a name")

    @property
    def levels(self) -> tuple[str, ...]:
        return tuple(lv for lv in LEVELS if any(c.level == lv for c in self.commands))

    def allowed(self, levels: list[str] | None) -> set[str]:
        """The levels a case's option allows, the sheet's if None. An empty list, which leaves none, is refused."""
        if levels is None:
            return set(self.levels)
        if not levels or set(levels) - set(LEVELS):
            raise ValueError(f"{self.id}: robot option levels names one or more of {LEVELS}, not {levels!r}")
        return set(levels)

    def check(self, cmd: Any, levels: set[str] | None = None) -> tuple[str | None, dict]:
        """(why the command is refused, or None; its arguments, typed and with the defaults filled in)."""
        if not isinstance(cmd, dict):
            return f"a command is a mapping with a 'verb', got {type(cmd).__name__}", {}
        name = cmd.get("verb")
        c = self.by_name.get(name)
        if c is None:
            return (f"unknown command {name!r} for the {self.product}; its commands are "
                    f"{', '.join(x.name for x in self.commands if x.emulated)}"), {}
        if not c.emulated:
            return f"{name} exists on the real {self.product} but RTB does not emulate it yet", {}
        if levels is not None and c.level not in levels:
            return f"{name} ({c.level} level) is not available in this case; allowed levels: {sorted(levels)}", {}
        given = {k: v for k, v in cmd.items() if k != "verb"}
        extra = sorted(set(given) - {a.name for a in c.args})
        if extra:
            return f"{name}: unknown argument(s) {extra}; it takes {c.signature()}", {}
        out = {}
        for a in c.args:
            if a.name not in given:
                if a.default is REQUIRED:
                    return f"{name}: {a.name} is required ({a.describe()})", {}
                out[a.name] = a.default
                continue
            value, reason = _coerce(a, given[a.name])
            if reason:
                return f"{name}: {reason}", {}
            out[a.name] = value
        return None, out

    def datasheet(self, levels: set[str] | None = None, camera_hz: float | None = None) -> str:
        """What a developer of the real robot has. `camera_hz` is how many new pictures a second the simulation
        serves."""
        lines = [f"## Datasheet: {self.maker} {self.product}", "", f"- Interface: {self.interface}",
                 f"- Body: {self.body}", f"- Position: {self.pose}"]
        if self.sensors:
            lines += ["", "Sensors:"]
            lines += [f"- {s.name} ({s.kind}): {s.spec}" + (f"; {s.rate_hz:g} Hz" if s.rate_hz else "")
                      for s in self.sensors]
        if self.cameras:
            lines += ["", "Cameras:"]
            late = self.cameras[0].latency_s
            served = (f"; in this simulation, a new picture {camera_hz:g} times a second, arriving "
                      + (f"at least {late:g} s after it is taken, as rendering allows" if late
                         else "as soon after it is taken as rendering allows")) if camera_hz else ""
            lines += [f"- {c.name}: {c.real}{c.drawn()}{served}" for c in self.cameras]
        lines += ["", "Commands (sent through the product's own link, with its own client):"]
        for c in self.commands:
            if not c.emulated or (levels is not None and c.level not in levels):
                continue
            lines.append(f"- {c.name} [{c.level}]: {c.doc}")
            lines += [f"  - {a.describe()}" for a in c.args]
        if self.state:
            lines += ["", "State (what the robot reports on its link, by the SDK's own names):"]
            lines += [f"- {f.name}" + (f" ({f.unit})" if f.unit else "") + f": {f.doc.rstrip('.')}"
                      + (f"; {f.rate_hz:g} Hz" if f.rate_hz else "") for f in self.state]
        if self.notes:
            lines += ["", "Simulation notes:"] + [f"- {n}" for n in self.notes]
        return "\n".join(lines)


def _num(x) -> str:
    return "" if x is None else f"{x:g}"


def _coerce(a: Arg, v: Any) -> tuple[Any, str | None]:
    if a.type == "bool":
        if not isinstance(v, bool):
            return None, f"{a.name} must be true or false"
        return v, None
    if a.type == "str":
        if not isinstance(v, str):
            return None, f"{a.name} must be a string"
        if a.choices and v not in a.choices:
            return None, f"{a.name} must be one of {list(a.choices)}"
        return v, None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None, f"{a.name} must be a number ({a.describe()})"
    try:
        finite = math.isfinite(v)
    except OverflowError:
        finite = False
    if not finite:
        return None, f"{a.name} must be finite"
    if a.type == "int":
        if float(v) != int(v):
            return None, f"{a.name} must be a whole number"
        v = int(v)
    else:
        v = float(v)
    if a.choices and v not in a.choices:
        return None, f"{a.name} must be one of {list(a.choices)}"
    lo = -math.inf if a.lo is None else a.lo
    hi = math.inf if a.hi is None else a.hi
    if not lo <= v <= hi:
        if a.clamp:
            return type(v)(min(max(v, lo), hi)), None
        return None, f"{a.name} {v:g} is outside {_num(a.lo)}..{_num(a.hi)}" + (f" {a.unit}" if a.unit else "")
    return v, None
