"""What a trial asks of its machine's keeper, built in one place. An ask names the trial's kind: its robot's board, how
many share the world, the world, and what its cameras draw and on what. The keeper counts a trial at what its kind was
measured to use (rtb/keeper/kinds.py), and an unseen kind at the most the ask says.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from ...install import images
from ...keeper import kinds
from ...keeper.client import Ask
from ...render import start
from .. import gpus
from . import Realtime

if TYPE_CHECKING:
    from ...box.share import Share

DISK_CAP = 4 << 30  # bytes the robot's container may write of its own (chosen)
# A robot with no container of its own, driven in its world's process: a quarter of a CPU there (assumed)
IN_ITS_WORLD = kinds.Board(cpus=0.0, memory_gb=0.0, world_cpus=0.25)


@dataclass(frozen=True)
class CameraAsk:
    """The cameras a trial's world draws: `views` are a name and size each ("front 640 x 480"), at `hz` sets a
    second."""

    kit: str
    world: str
    views: tuple[str, ...]
    hz: float

    @classmethod
    def of(cls, case, option: dict | None = None) -> CameraAsk | None:
        """What `case`'s robot's cameras draw, by `option` in place of the case's; None with none. A match's sides are
        alike and drawn apart, so side a's stands for both."""
        from ...robots import imported_traits
        from ...robots import kit_module, sheet_for
        from ...render.optics import imported_views, served_hz

        view = case.sides()[0]
        options = view.robot.options or {}
        sheet = sheet_for(view.robot.name)
        if sheet is None or not sheet.cameras:
            traits = imported_traits(view.robot.name)
            if traits is None:
                return None
            cameras = imported_views(traits, {**options, "camera": option} if option else options)
            if not cameras:
                return None
            views = tuple(f"{c['name']} {c['width']} x {c['height']}" + (" + depth" if c["depth"] else "")
                          for c in cameras)
            return cls(traits.name, view.world, views, cameras[0]["hz"])
        primary, *further = sheet.cameras
        camera = option or options.get("camera")
        hz = served_hz(camera, primary)
        if hz is None:
            return None
        # a kit whose own buffers can't rescale draws at the device's size
        cfg = camera if isinstance(camera, dict) else {}
        fixed = kit_module(view.robot.name).Kit.PICTURES_FIXED_SIZE
        width, height = primary.size({} if fixed else cfg)
        views = [f"{primary.name} {width} x {height}" + (" + depth" if cfg.get("depth") else "")]
        views.extend(f"{c.name} {c.width} x {c.height}" for c in further)
        return cls(view.robot.name, view.world, tuple(views), float(hz))

    def said(self, by: str) -> str:
        return f"{self.kit}: {', '.join(self.views)} at {self.hz:g} Hz, by {by}'s renderer"


def _gb(memory: str) -> float:
    """A container's memory limit as Docker writes it ("4g", "512m"), in GiB."""
    units = {"k": 2.0**-20, "m": 2.0**-10, "g": 1.0}
    text = memory.strip().lower()
    return float(text[:-1]) * units[text[-1]] if text[-1] in units else float(text) / 2**30


def board_of(robot: Realtime | None) -> kinds.Board:
    """A robot's own computer, for one never measured: its container's limits, and what its world runs beside the
    physics."""
    if robot is None:
        return IN_ITS_WORLD
    return kinds.Board(cpus=float(robot.cpus), memory_gb=_gb(robot.memory), world_cpus=float(robot.world_cpus))


def ask_of(robot: Realtime | None, name: str, *, world: str | None = None, robots: int = 1, renderers: int = 0,
           cameras: CameraAsk | None = None, boxes: tuple = (), solver: str | None = None) -> Ask:
    """What a trial of `robots` of `robot` (None: with no container of its own) on one world asks. `name` is its
    board's. `boxes`: each solver's share, on which a login's writes on its robot
    are counted."""
    say = cameras.said if cameras is not None else lambda by: f"{renderers} drawn by {by}'s renderer"
    return _ask(name, (robot,) * robots, world, [say] if renderers else [], [(share, robot) for share in boxes],
                solver)


def ask_roster(case, *, boxes: dict, cameras: tuple[str, ...], option: dict | None = None,
               solver: str | None = None) -> Ask:
    """The same for a roster: every robot's computer, but only the requested cameras and solver boxes."""
    from ...kits.wire import realtime

    kits = {r.entity: realtime(r.name) for r in case.robots}
    says = []
    for view in case.sides():
        if view.robot.entity in cameras:
            spec = CameraAsk.of(view, option)
            says.append(spec.said if spec else lambda by, name=view.robot.name: name)
    return _ask("roster " + "+".join(r.name for r in case.robots), tuple(kits.values()), case.world, says,
                [(share, kits[side]) for side, share in boxes.items()], solver)


def _ask(name: str, robots: tuple[Realtime | None, ...], world: str | None, says: list[Callable[[str], str]],
         boxes: list[tuple[Share, Realtime | None]], solver: str | None) -> Ask:
    """`says`: what each camera draws, given whose renderer draws it. `boxes`: each solver's share, and its robot."""
    devices = (tuple(g.device for g in gpus.candidates()) or (gpus.CPU,)) if says else ()
    by = "the CPU" if devices == (gpus.CPU,) else "a GPU"
    # What another version of the renderer drew too late says nothing of this one
    version = f" [{images.base_key(start.image(devices[0]))[:8]}]" if says else ""
    boards = tuple(board_of(robot) for robot in robots)
    shares = tuple(share.counted(DISK_CAP / 2**30 if robot is not None and robot.login else 0.0)
                   for share, robot in boxes)
    return Ask(kinds.key(name, len(robots), world, ", ".join(say(by) for say in says) + version),
               kinds.unmeasured_boards(boards, bool(says)), shares, devices, cores=max(b.cpus for b in boards),
               solver=solver if shares else None, world=world)
