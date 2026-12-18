"""What a trial asks of its machine's keeper (rtb/keeper/client.py's `Ask`), built in one place, so the seal, a
lone stack, a run's machines and `rtb doctor` cannot ask for different things.

An ask names the trial's **kind**, which is what decides its use: its robot's board, how many of it share the world,
the world, and what its cameras draw and on what. The keeper counts a trial at what trials of its kind were measured
to use on this machine (rtb/keeper/kinds.py). For a kind it has never seen the ask says the most one may use: the
boards' whole limits, a CPU for the world and what it runs beside for each robot, and a camera's memory. Each
solver's box is counted at what its share guarantees it, whatever was measured (rtb/box/share.py).

- `ask_of` builds every ask: a robot's trial by its declaration and what stands beside it.
- `ask_for` is a case's: what its trial would ask, before there is one. A trial's own (rtb/trial/trial.py) and a
  recording's (rtb/testing/room.py) both come from it.

Until 1 December 2026 an ask was a reservation, which admission.py judged against eight limits of its own: whole
CPUs for each container, counts of stacks a robot, renderer slots, and whether its run was billed.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...keeper import kinds
from ...keeper.client import Ask
from ...render import start as render_start
from .. import gpus
from . import Realtime

DISK_CAP = 4 << 30  # bytes the robot's container may write of its own (decided on 5 November)
# A robot that has no computer of its own (the Crazyflie): its firmware is stepped in its world's process, which is
# counted another CPU for it until its trials are measured.
HOSTED = kinds.Board(cpus=0.0, memory_gb=0.0, world_cpus=1.0)
# An imported L1 robot driven by RTB's lightweight in-process ROS 2 wire (`ImportedRos2Wire`): zero extra container,
# 25-178x RT MuJoCo physics, ~0.25 CPU actual overhead -> boosts cold-start parallel density cleanly.
INPROCESS_ROS2 = kinds.Board(cpus=0.0, memory_gb=0.0, world_cpus=0.25)


@dataclass(frozen=True)
class CameraAsk:
    """The cameras a trial's world draws: its kit's, as drawn (`kit`: the kit's name, or where its case's look draws
    through its lens `<kit> look calibrated`: `drawn_as`), in `world`, each named with its picture's size (`views`: "front
    640 x 480"), at `hz` sets a second, its case's."""

    kit: str
    world: str
    views: tuple[str, ...]
    hz: float
    samples: int = 4
    shots: bool = False

    def gl_scene(self, *, on_gpu: bool = True) -> str | None:
        from ...core.world import WorldMap, uses_place

        if uses_place(WorldMap.load(self.world)):
            return None
        if on_gpu and not self.shots and render_start.backend("gpu:0") == "filament":
            return None
        return f"{self.world}@{self.samples}"

    @classmethod
    def of(cls, case, option: dict | None = None) -> CameraAsk | None:
        """What `case`'s robot's cameras draw: its kit's sheet's cameras, at the rate the case serves them
        (rtb/mujoco/camera.py's `served_hz`), or `option`'s where a seal's camera option takes the case's place; None
        with the camera off, or for a robot with none. A match's two robots are one kit with one side's options
        (rtb/trial/trial.py), each side's camera a part of its own in the renderer: what one part draws is a
        side's, side a's."""
        from ...core.categories import imported_traits
        from ...kits import kit_module, sheet_for
        from ...mujoco.camera import imported_views, served_hz

        view = case.sides()[0]
        options = view.robot.options or {}
        sheet = sheet_for(view.robot.name, options)
        if sheet is None or not sheet.cameras:
            traits = imported_traits(view.robot.name)
            if traits is None:
                return None
            cameras = imported_views(traits, {**options, "camera": option} if option else options)
            if not cameras:
                return None
            views = tuple(f"{c['name']} {c['width']} x {c['height']}" + (" + depth" if c["depth"] else "")
                          for c in cameras)
            cfg = option or options.get("camera")
            return cls(traits.name, view.world, views, cameras[0]["hz"],
                       int(cfg.get("samples", 4)) if isinstance(cfg, dict) else 4)
        primary, *further = sheet.cameras
        camera = option or options.get("camera")
        hz = served_hz(camera, case.look, primary)
        if hz is None:
            return None
        # Native rings that cannot rescale images pin the primary to the device's dimensions.
        cfg = camera if isinstance(camera, dict) else {}
        fixed = getattr(kit_module(view.robot.name).Kit, "PICTURES_FIXED_SIZE", False)
        width = primary.width if fixed else cfg.get("width", primary.width)
        height = primary.height if fixed else cfg.get("height", primary.height)
        views = [f"{primary.name} {width} x {height}" + (" + depth" if cfg.get("depth") else "")]
        views.extend(f"{c.name} {c.width} x {c.height}" for c in further)
        shots = any(bool((r.options or {}).get("launcher")) for r in case.robots)
        return cls(drawn_as(view.robot.name, case.look), view.world, tuple(views), float(hz),
                   int(cfg.get("samples", 4)), shots=shots)

    def said(self, on_gpu: bool) -> str:
        """As a kind names it: what is drawn, how often, and by what sort of device's renderer (rtb/render/; until 1
        December 2026 each world drew its own, and a kind of then is another kind)."""
        device = "a GPU" if on_gpu else "the CPU"
        return f"{self.kit}: {', '.join(self.views)} at {self.hz:g} Hz, by {device}'s renderer"


def drawn_as(kit: str, look: str) -> str:
    """The name a kit's cameras go by in a trial's kind under a case's `look` (rtb/core/case.py's `Look`): the
    kit's, or for a kit whose look calibrated draws its first camera through its lens (the Pupper's: rtb/mujoco/lens.py's
    faces and remap, which cost more to draw), `<kit> look calibrated`. Elsewhere calibrated draws the same pictures at another
    rate."""
    from ...kits import sheet_for

    sheet = sheet_for(kit)
    lens = sheet is not None and bool(sheet.cameras) and sheet.cameras[0].lens is not None
    return f"{kit} look calibrated" if look == "calibrated" and lens else kit


def _gb(memory: str) -> float:
    """A container's memory limit as Docker writes it ("4g", "512m"), in GiB."""
    units = {"k": 2.0**-20, "m": 2.0**-10, "g": 1.0}
    text = memory.strip().lower()
    return float(text[:-1]) * units[text[-1]] if text[-1] in units else float(text) / 2**30


def board_of(robot: Realtime | None, name: str = "") -> kinds.Board:
    """A robot's own computer, as the keeper counts one never measured: its container's limits, and what its world
    runs beside the physics for it; a robot with no container, `INPROCESS_ROS2` (imported L1) or `HOSTED` (firmware)."""
    if robot is None:
        if name:
            from ...core.categories import is_imported_robot

            if is_imported_robot(name):
                return INPROCESS_ROS2
        return HOSTED
    return kinds.Board(cpus=float(robot.cpus), memory_gb=_gb(robot.memory), world_cpus=float(robot.world_cpus))


def ask_of(robot: Realtime | None, name: str, *, world: str | None = None, robots: int = 1, renderers: int = 0,
           cameras: CameraAsk | None = None, boxes: tuple = (), device: str | None = None,
           solver: str | None = None) -> Ask:
    """What a trial of `robot` (its declaration, or None for a robot with no container of its own; `name`, its
    board's) asks: `robots` of it against one world (a match's: 2) in `world`; `renderers` drawing `cameras`, on any
    device the setting allows (rtb/hosts/gpus.py's `candidates`) or on `device`, where its first boot drew; and a
    box for each solver (`boxes`: each one's share, rtb/box/share.py), a login's writes on its robot counted with its
    solver's."""
    devices = _devices(device) if renderers else ()
    on_gpu = bool(devices) and devices != (gpus.CPU,)
    drawn = None if not renderers else cameras.said(on_gpu) if cameras is not None else (
        f"{renderers} drawn by {'a GPU' if on_gpu else 'the CPU'}'s renderer")
    if on_gpu and (tag := render_start.kind_tag(on_gpu)):
        drawn = f"{drawn} [{tag}]"
    board = board_of(robot, name)
    use = kinds.unmeasured(board, robots, bool(renderers))
    login_gb = DISK_CAP / 2**30 if robot is not None and robot.login else 0.0
    return Ask(kinds.key(name, robots, world, drawn), use, tuple(share.counted(login_gb) for share in boxes), devices,
               cores=board.cpus, gl_scene=cameras.gl_scene(on_gpu=on_gpu) if devices and cameras else None,
               solver=solver if boxes else None, world=world)


def _devices(device: str | None) -> tuple[str, ...]:
    if device is not None:
        return (device,)
    return tuple(gpu.device for gpu in gpus.candidates()) or (gpus.CPU,)


def ask_roster(case, *, boxes: dict, cameras: tuple[str, ...], option: dict | None = None,
               device: str | None = None, solver: str | None = None) -> Ask:
    """Count every computer, but only the requested cameras and solver boxes."""
    from ...kits.wire import realtime

    devices = _devices(device) if cameras else ()
    kits = {r.entity: realtime(r.name) for r in case.robots}
    boards = tuple(board_of(kits[r.entity], r.name) for r in case.robots)
    shares = tuple(share.counted(DISK_CAP / 2**30 if kits[s] and kits[s].login else 0.0)
                   for s, share in boxes.items())
    drawn = []
    scenes = set()
    on_gpu = bool(devices) and devices != (gpus.CPU,)
    for view in case.sides():
        if view.robot.entity in cameras:
            spec = CameraAsk.of(view, option)
            if spec and (scene := spec.gl_scene(on_gpu=on_gpu)):
                scenes.add(scene)
            drawn.append(spec.said(on_gpu) if spec else view.robot.name)
    if drawn and on_gpu and (tag := render_start.kind_tag(on_gpu)):
        drawn.append(f"[{tag}]")
    name = "roster " + "+".join(r.name for r in case.robots)
    return Ask(kinds.key(name, len(boards), case.world, ", ".join(drawn)),
               kinds.unmeasured_boards(boards, bool(cameras)), shares, devices, cores=max(b.cpus for b in boards),
               gl_scene=",".join(sorted(scenes)) or None, solver=solver if shares else None, world=case.world)


def ask_for(case, robot: str, *, sealed: bool, share=None, camera: dict | bool | None = None,
            device: str | None = None, solver: str | None = None) -> Ask:
    """What a trial of `case` (a `Case`) with `robot` asks (the module's text): sealed, with a box of `share`
    (rtb/box/share.py's `Share`, by default its defaults) for each of its sides, or not; its cameras where the solver
    is given them, or as `camera` says in the case's place (False: off; a dict: the robot's camera option, a
    measurement's rate)."""
    from ...box.share import Share

    from ...core.categories import has_camera
    from ...core.pairs import case_for
    from ...kits.wire import realtime

    played = case_for(case, robot)
    views = played.sides()
    if played.roster is not None or played.scripted:
        return ask_roster(played, boxes={v.robot.entity: share or Share() for v in views if sealed},
                          cameras=tuple(v.robot.entity for v in views if camera is not False and has_camera(v, sealed)),
                          option=camera if isinstance(camera, dict) else None, device=device, solver=solver)
    declared = realtime(robot)
    renderers = 0 if camera is False else sum(has_camera(view, sealed) for view in views)
    return ask_of(declared, declared.image if declared is not None else robot, world=views[0].world,
                  robots=len(views), renderers=renderers,
                  cameras=CameraAsk.of(played, camera if isinstance(camera, dict) and camera else None)
                  if renderers else None,
                  boxes=((share or Share()),) * len(views) if sealed else (), device=device, solver=solver)
