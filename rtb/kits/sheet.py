"""A robot kit's datasheet: what the real product is, senses and accepts, as its maker documents it.

A sheet is engine-neutral: no MuJoCo here. It is the one description that
- validates every command an agent sends (`Sheet.check`), with the reason a refusal gives;
- writes the agent's datasheet (`datasheet`, in the prompt) and the robot tools' text (`command_help`,
  `observe_help`), so the agent learns the robot the way a developer of the real one would.

Every number carries its evidence: **V** = vendor page, docs or source read; **A** = third-party or
search only; **M** = memory or RTB's own assumption where the maker publishes nothing. `Sheet.notes` say plainly where
RTB's emulation differs from the product.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..mujoco.lens import DoubleSphere

REQUIRED = object()  # an Arg default: the command is refused without it
LEVELS = ("velocity", "move", "action", "joint", "autonomy", "system")
LEVEL_NOTES = {
    "velocity": "continuous velocity or stick commands",
    "move": "relative moves the firmware carries out (a distance, an angle)",
    "action": "goals the robot's own controller carries out and reports on",
    "joint": "joint or servo targets",
    "autonomy": "the vendor's own navigation, docking or obstacle avoidance",
    "system": "modes, streams, settings and resets",
}


@dataclass(frozen=True)
class Arg:
    name: str
    type: str = "float"  # float | int | bool | str
    unit: str = ""
    lo: float | None = None
    hi: float | None = None
    default: Any = REQUIRED
    choices: tuple = ()
    clamp: bool = False  # out of range is clipped, as the product does, instead of refused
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
    emulated: bool = True  # False: listed because the product has it, refused because RTB does not emulate it yet
    ev: str = "V"
    sealed_doc: str = ""  # what a sealed agent is told instead, where `doc` is true only of the robot tools

    @property
    def handler(self) -> str:
        """The kit's method that runs it: `on_<name>`, a query's `?` written `_q` (`battery?` is `on_battery_q`)."""
        return "on_" + self.name.replace("?", "_q")

    def signature(self) -> str:
        return f"{self.name} {{{', '.join(a.name + ('?' if a.default is not REQUIRED else '') for a in self.args)}}}"


@dataclass(frozen=True)
class Sensor:
    """A sensor the product carries. `tools`: what it senses reaches the agent through `observe` (its state or a
    camera); False for a sensor only the product's link carries (the TurtleBot3's, on its ROS 2 topics), which the
    datasheet names only to an agent on that link."""
    name: str
    kind: str
    spec: str  # what the maker's sheet says
    rate_hz: float | None = None
    emulation: str = ""  # how RTB produces it, noise included
    ev: str = "V"
    tools: bool = True


@dataclass(frozen=True)
class StateField:
    """One item of what `observe` reports, under `state`. `wire`: the product's own link carries it too, so a sealed
    agent is told of it; False for an item only the robot tools have (the Crazyflie's `param`, which cflib's
    param.get_value returns itself). `tools`: `observe` reports it; False for an item only the product's link carries
    (the TurtleBot3's /odom, which its robot computer publishes over ROS 2)."""
    name: str
    doc: str
    unit: str = ""
    rate_hz: float | None = None
    wire: bool = True
    tools: bool = True


@dataclass(frozen=True)
class Camera:
    """A camera the product carries. `fovy_deg` is the vertical field of view as rendered; `real` the maker's stream.
    The mount is in the frame of body `link` (x forward, z up); `pitch_deg` negative looks down. A camera after the
    first may instead be one of the body model's own cameras (`model_camera`, an MJCF `<camera>`, unprefixed), posed
    as the model poses it: LeKiwi's wrist camera is Menagerie's SO-101 `wrist_cam`. Such a camera's picture may be
    turned by the product's driver (`rotate`, degrees clockwise: LeRobot turns LeKiwi's wrist camera's 90); its width,
    height and field are then the turned picture's, as the agent gets it, and it is drawn as its sensor sees it.

    How frames reach the agent: `stamped` says whether each carries the time it was taken (`t`, as a
    ROS image's header does); a raw video stream has none, so by default it does not. `latency_s` is how old a frame is
    by the time the agent can read it: it is served only once it is that old (the newest frame at least that old).
    A product's cameras are drawn together, at one rate, so the first camera's stamp and latency hold for them all.

    That rate is the case's (its robot option `camera`'s `hz`), unless the first camera sets `hz`: the new pictures a
    second its product is shown at in every case, which a robot swapped into a case takes in place of the case's
    (`Case.with_robot`). The Microduck's is 30, the rate its own stream sends.

    With `look: calibrated`, `real_hz` is required. The first camera uses its calibrated lens where
    available, and `real_calibrated` describes that image to the solver when it differs from `real`.
    """
    name: str
    real: str
    fovy_deg: float
    link: str
    pos: tuple[float, float, float]
    pitch_deg: float = 0.0
    width: int = 640
    height: int = 480
    ev: str = "V"
    stamped: bool = False
    latency_s: float = 0.0
    model_camera: str = ""
    rotate: int = 0
    hz: float | None = None  # the product's own rate, in every case (the class's text); None: the case's
    real_hz: float | None = None  # the product's own rate, under look calibrated (the class's text); None: it states none
    lens: DoubleSphere | None = None  # the maker's calibration of its lens, drawn under look calibrated; None: a pinhole
    real_calibrated: str = ""  # its line under look calibrated, where `real` describes basic's drawing; empty: `real`


@dataclass(frozen=True)
class Pace:
    """How long this body's scripted reference takes over a way along the map: `start_s + length / speed_mps`,
    `leg_s` for each straight leg of the way after the first, `dock_s` more for a Dock, and `find_s` more for a Find,
    with a flyer's descent to the thing. Fitted from the body's recorded runs (tests/baselines/), not read from the
    maker's sheet: it sets the time limit of a task with no recorded run (rtb/core/estimate.py), and no agent is told
    it."""

    start_s: float  # what a task costs besides its length: setting off, the first turn, the check's hold
    speed_mps: float
    dock_s: float = 0.0  # what a Dock costs more (a flyer's landing)
    leg_s: float = 0.0  # what each straight leg after the first costs: the reference stops at a waypoint and turns
    find_s: float = 0.0  # what a Find costs more: it slows to a stop beside its thing, where a Go is timed in passing
    # what the fitted time is multiplied by, so that the estimate errs long: no recorded task of the body took longer
    # than its estimate, with headroom for the next recording (`rtb dev pace` works it out)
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
    state: tuple[StateField, ...]
    cameras: tuple[Camera, ...] = ()
    notes: tuple[str, ...] = ()  # where the emulation differs from the product
    sources: tuple[str, ...] = ()
    # None: a task of this body with no recorded run keeps its case's `limit_s`
    pace: Pace | None = None
    by_name: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "by_name", {c.name: c for c in self.commands})
        bad = [c.name for c in self.commands if c.level not in LEVELS]
        if bad:
            raise ValueError(f"{self.id}: commands with an unknown level: {bad}; levels are {LEVELS}")
        if len(self.by_name) != len(self.commands):
            raise ValueError(f"{self.id}: two commands share a name")

    # ---------------------------------------------------------------- commands
    @property
    def levels(self) -> tuple[str, ...]:
        return tuple(lv for lv in LEVELS if any(c.level == lv for c in self.commands))

    def allowed(self, levels: list[str] | None) -> set[str]:
        """The command levels a case's `levels` option allows: all the sheet has when it gives none (None). An empty
        list, which would leave the robot no command, and a level that is none of LEVELS are refused."""
        if levels is None:
            return set(self.levels)
        if not levels or set(levels) - set(LEVELS):
            raise ValueError(f"{self.id}: robot option levels names one or more of {LEVELS}, not {levels!r}")
        return set(levels)

    def check(self, cmd: Any, levels: set[str] | None = None) -> tuple[str | None, dict]:
        """(why the command is refused, or None; its arguments with defaults filled in and types made right)."""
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

    # ---------------------------------------------------------------- text
    def command_help(self, levels: set[str] | None = None) -> str:
        """The robot tools' `command` text: one line per command the agent may send."""
        lines = [f"Send one {self.product} command: verb is the command's name, args its arguments "
                 "(units and ranges as below). Returns ok, or the reason the robot refused it."]
        for c in self.commands:
            if not c.emulated or (levels is not None and c.level not in levels):
                continue
            args = "; ".join(a.describe() for a in c.args) or "no arguments"
            lines.append(f"{c.name} [{c.level}]: {c.doc} Args: {args}.")
        return "\n".join(lines)

    def observe_help(self) -> str:
        cams = ", ".join(c.name for c in self.cameras)
        shown = ", ".join(f.name for f in self.state if f.tools) or "empty: the robot reports only on its own link"
        text = (f"The {self.product}'s state as its SDK reports it: t (s since switch-on) and `state` ({shown}); see "
                "the datasheet for units.")
        if cams:
            text += (f" With a camera streaming ({cams}), also its latest image; image=false skips it."
                     if len(self.cameras) == 1 else
                     f" With its cameras streaming ({cams}), also their latest images, in that order, taken together; "
                     "image=false skips them.")
        return text

    def datasheet(self, levels: set[str] | None = None, tools: bool = True, camera_hz: float | None = None,
                  look: str = "basic") -> str:
        """What a developer of the real robot has: the product, its body, sensors, commands and state. `tools`: the
        commands are sent through the `command` tool and the state read with `observe`; without, both go through the
        product's own client (a sealed agent, which has neither tool), so no line names them. Each mode lists only the
        sensors and the state its agent gets, and a heading with nothing under it is left out. `camera_hz`: how many
        new pictures a second the simulation serves (`served_hz`, from the case), which each camera's line states
        beside the maker's rate, with how old a picture is when it arrives: the camera's `latency_s`, or more where
        the renderer takes longer to draw it (each run's result gives the renderer's: `plant.camera`). `look`: the
        case's, under which each camera's line is its `real_calibrated` where it has one."""
        lines = [f"## Datasheet: {self.maker} {self.product}", "", f"- Interface: {self.interface}",
                 f"- Body: {self.body}", f"- Position: {self.pose}"]
        sensors = [s for s in self.sensors if s.tools or not tools]
        if sensors:
            lines += ["", "Sensors:"]
            lines += [f"- {s.name} ({s.kind}): {s.spec}" + (f"; {s.rate_hz:g} Hz" if s.rate_hz else "")
                      for s in sensors]
        if self.cameras:
            lines += ["", "Cameras:"]
            late = self.cameras[0].latency_s  # the cameras are drawn together: the first one's holds for all
            served = (f"; in this simulation, a new picture {camera_hz:g} times a second, arriving "
                      + (f"at least {late:g} s after it is taken, as rendering allows" if late
                         else "as soon after it is taken as rendering allows")) if camera_hz else ""
            lines += [f"- {c.name}: {c.real_calibrated if look == 'calibrated' and c.real_calibrated else c.real}{served}"
                      for c in self.cameras]
        lines += ["", "Commands (`command` tool; verb = the command, args = its arguments):" if tools
                  else "Commands (sent through the product's own link, with its own client):"]
        for c in self.commands:
            if not c.emulated or (levels is not None and c.level not in levels):
                continue
            lines.append(f"- {c.name} [{c.level}]: {c.doc if tools else c.sealed_doc or c.doc}")
            lines += [f"  - {a.describe()}" for a in c.args]
        state = [f for f in self.state if (f.tools if tools else f.wire)]
        if state:
            lines += ["", "State (`observe`, under `state`):" if tools
                      else "State (what the robot reports on its link, by the SDK's own names):"]
            lines += [f"- {f.name}" + (f" ({f.unit})" if f.unit else "") + f": {f.doc.rstrip('.')}"
                      + (f"; {f.rate_hz:g} Hz" if f.rate_hz else "") for f in state]
        if self.notes:
            lines += ["", "Simulation notes:"] + [f"- {n}" for n in self.notes]
        return "\n".join(lines)

    def status(self, levels: set[str] | None = None) -> dict:
        return {"robot": self.id, "product": f"{self.maker} {self.product}",
                "commands": [c.name for c in self.commands
                             if c.emulated and (levels is None or c.level in levels)]}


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
    except OverflowError:  # a whole number beyond any float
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
