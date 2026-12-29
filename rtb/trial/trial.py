"""One trial on one machine, from the room the keeper gives it to the removal of the last thing it made.

- **The world** runs `python -m rtb.trial` (world.py): physics, devices, referee, recorder.
- **A robot** with a computer of its own (`REALTIME`) has a container on a private network (stack.py), and its world is
  on none. Any other is stepped in its world, which joins its side's network to serve only its radio.
- **A side** is played by a solver in a box (`SOLVER`), by the house, or by a tool its user attaches by hand (`TOOL`).
- **A box** is on its own robot's network and no other. Its proxy, its only way out, refuses private addresses, so a
  match's sides cannot reach each other. It holds no capability, so not even its root can forge a frame.
- **The cut**: once a side's part is over, a container in the box's network namespace drops every frame but the proxy's.
  The solver's model can still give its last answer and token count.
- **The clock** starts once everything is set up, so no setup is on it: on the real-time host the world holds its ready
  line till then (`HOLD`, `AGENT_SET`), and elsewhere it waits for a first word (`start_clock`)."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .. import record
from ..box import login, subnets
from ..box.network import WayOut
from ..box.share import Share
from ..box.solver import WORK, WORK_KEEP_BYTES, end_programs
from ..core import ending, lifeline, stopping
from ..core.case_arg import CaseArg
from ..core.ending import READY, RESULT, Stopped, clear, gone_why, killed_why
from ..hosts.room import BootFailed, MachineUnready, WorldGone, WorldKilled
from ..hosts import docker_cli, gpus
from ..hosts.docker_cli import APART, HOST_DISK_MIN_GB, LABEL, STEP_S
from ..hosts.realtime import AGENT_SET, BOOTED, CUT_DONE, HOLD, cut_of, evidence, volume_of
from ..hosts.realtime.asks import DISK_CAP, CameraAsk, ask_of, ask_roster
from ..hosts.realtime.cgsample import AGENT_CPU
from ..hosts.teardown import run_step, say, shielded
from ..install import images as _images
from ..keeper import client as keeper
from ..keeper.wire import BOX, OTHER, WORLD
from . import boxes, wiring
from .boxes import TASKS, TASKS_ENV
from .watch import Watch

if TYPE_CHECKING:
    from .stack import Stack

TAG = _images.TAG
IMAGES = {name: _images.ref(name) for name in _images.SEAL}
FIRST_WORD_S = 120.0  # a lockstep world's clock waits this long for `start_clock`, or its episode ends unplayed
LINGER_S = 900.0  # the world answers "over" to a solver still at work, until its trial stops it
# A world stopped after its result has this long to close its cameras (up to 10 s: they record the last frames)
CLOSE_TIMEOUT_S = 30.0
WORLD_BOX = "/run/rtb-box"  # the box's volume in the world's container (a match's: `-<side>` after it)
READY_TIMEOUT_S = 180.0  # the world's start, its cameras' and its models' loading included
RESULT_LOOK_S = 2.0  # how often Docker is asked whether the world still runs, while `result` waits
START_LOOK_S = 0.5
READY_LOOK_S = 0.05
# The folder of the box's volume where a test bed's login keys wait for the tool
LOGIN_KEYS = "login"
REALTIME_READY_S = 300.0  # the world's start and the robot's boot, under a builder's load
# For the world to say its boot failed, when the robot's container went while the trial set up beside it
BOOT_GONE_S = 15.0
REMOVE_S = 600.0  # for the keeper to remove the trial's things, its queue's wait included
WORK_KEEP_S = 60.0  # to read a box's `/work` out of its container
SOLVER, TOOL = "solver", "tool"  # who plays a side, beside the house's levels
WORLD_PYTHON = "/rtb/.venv/bin/python"  # in the world's image
WORLD_MAIN = ["-m", "rtb.trial"]


def build(*names: str, robot: str | None = None) -> None:
    """Make those of this tree's images that are missing: the ones `names` names, else the world's, the box's, the
    proxy's and the one `robot`'s kit declares."""
    from ..kits.wire import realtime

    declared = realtime(robot) if robot else None
    _images.ensure(*(names or (*IMAGES, *([declared.image] if declared else []))))


def prepare_camera(case_path: str | Path, seed: int) -> None:
    """Render the pictures the world's cameras read into the render cache, which its container can't write to."""
    from ..core.case import load_case
    from ..core.safety import company
    from ..core.world import WorldMap
    from ..places import compiler
    from ..places.people import people_visual
    from ..mujoco.picture import world_picture

    case = load_case(case_path)
    world = WorldMap.load(case.world).for_seed(seed)
    compiler.fetch(world, case.objects)
    world_picture(world, seed)
    if company(case):
        people_visual()


class Unjudged(RuntimeError):
    """RTB's own judging of a run failed after its solver had run, which is no solver's doing. It carries what there was
    by then."""

    def __init__(self, why: BaseException, result: dict, void: dict | None, scored: list[dict]):
        super().__init__(str(why) if isinstance(why, RuntimeError) else f"{type(why).__name__}: {why}")
        self.result, self.void, self.scored = result, void, scored

    def as_result(self) -> dict:
        """The run is void and run again, unless a failure of the solver's was scored already: RTB's hides none."""
        void = self.void or (None if self.scored else {"failure": "unjudged", "why": f"RTB's judging failed: {self}"})
        return {**self.result, "scored": self.scored, **({"void": void} if void else {})}


def _reassembled(container: str) -> int | None:
    try:
        said = docker_cli.docker("exec", container, "cat", "/proc/net/snmp", check=False, timeout=STEP_S)
    except subprocess.TimeoutExpired:
        return None
    rows = [line.split() for line in said.splitlines() if line.startswith("Ip:")]
    if len(rows) < 2 or "ReasmReqds" not in rows[0]:
        return None
    return int(rows[1][rows[0].index("ReasmReqds")])


def refusal(case, players: Mapping[str, str] | None = None) -> str | None:
    """Why a boxed trial cannot serve these players. Scripted robots belong to the world."""
    from ..core.categories import has_body
    from ..kits.wire import world_ros

    for spec in case.scripted:
        if not has_body(spec.name, case.engine):
            return f"scripted robot {spec.entity} has no {case.engine} body for {spec.name}"
    if why := _path_conflict(case):
        return why
    boxed = [r for r in case.robots if r.role == "solver" and (players or {}).get(r.entity, SOLVER) == SOLVER]
    if sum(world_ros(r.name) for r in boxed) > 1:
        return "a trial has room for one imported robot with a solver: they would share one ROS 2 network"
    return None


def _end(side: str) -> str:
    return "" if side == "robot" else f"-{side}"


def _path_conflict(case) -> str | None:
    """Why one robot's mounts or files would land on another's, or on the trial's own."""
    entities = {r.entity for r in case.robots}
    reserved = {record.WORLD, record.MACHINE, BOOTED, AGENT_SET, "boot-1"}
    if "robot" in entities:
        reserved.update((record.EYES, record.SOLVER))
    # Fresh stacks also clear any cut left by an earlier lone trial or match.
    for side in ("robot", "a", "b", *entities):
        reserved.update((cut_of(side), CUT_DONE + _end(side)))
    if conflict := entities & reserved:
        return f"roster entity {min(conflict)!r} conflicts with a trial path"
    # e.g. a device volume 'box-x' would mount over the task channel of 'x'.
    paths = [volume_of(e) for e in entities] + [WORLD_BOX + _end(s) for s in case.solver_entities]
    volumes = [_end(e) + suffix for e in entities for suffix in ("", "-camera")]
    marks = [m for s in case.solver_entities for m in (cut_of(s), CUT_DONE + _end(s))]
    if any(len(names) != len(set(names)) for names in (paths, volumes, marks)):
        return "roster entity names collide in the trial's volumes or cut markers"
    return None


def timing_args(limit_s: float | None, time_scale: float | None) -> list[str]:
    args = []
    if limit_s is not None:
        args += ["--limit-s", str(limit_s)]
    if time_scale is not None:
        args += ["--time-scale", str(time_scale)]
    return args


class Side:
    """One robot that someone plays: who does, what its things are called, and what of them is up."""

    def __init__(self, robot, player: str, tag: str, *, kit, link: bool, image: str | None, mount: str | None,
                 logins: Sequence[str]):
        from ..kits.wire import WIFI, kit_link

        self.name, self.robot, self.player = robot.entity, robot.name, player
        self.kit = kit  # its robot's own computer (`REALTIME`); None: its world steps it
        declared = kit_link(robot.name)  # None: it has no wire
        self.cable = declared.cable if declared else None
        self.link = (declared.radio if declared else WIFI) if link else None
        # a drone's camera stream has a radio of its own, beside its link
        filmed = link and declared and robot.options.get("camera") is not False
        self.stream = declared.camera_stream if filmed else None
        self.end = _end(self.name)  # of its things' names
        self.network, self.volume = f"rtb-seal-{tag}{self.end}", f"rtb-box-{tag}{self.end}"
        self.box, self.cutter = f"rtb-agent-{tag}{self.end}", f"rtb-cut-{tag}{self.end}"
        self.proxy, self.plug = f"rtb-proxy-{tag}{self.end}", f"rtb-plug-{tag}{self.end}"
        self.image, self.mount, self.logins = image or IMAGES["agent"], mount, list(logins)
        self.subnet: str | None = None  # its network's, where its world is on it
        self.address: str | None = None  # its robot's on its network
        self.fenced = False  # its proxy is up and fenced, and a second boot keeps it
        # Its box was asked of Docker: a `docker run` that fails can leave its container
        self.started = False
        self.lent: login.Lent | None = None
        self.given_back: list[str] = []
        self.fragments: int | None = None  # IP fragments its box took in: the robots' protocols send none

    @property
    def boxed(self) -> bool:
        return self.player == SOLVER

    @property
    def tooled(self) -> bool:
        return self.player == TOOL

    @property
    def served(self) -> bool:
        """Whether its world serves it a task channel."""
        return self.boxed or self.tooled

    @property
    def host(self) -> str:
        """Where its box finds its robot (`ROBOT_HOST`): on its cable, or in its container, or in its world."""
        if self.cable is not None:
            return self.cable.robot[0]
        if self.address is None:
            raise RuntimeError(f"the robot of side {self.name!r} has no address yet")
        return self.address

    @property
    def tool_network(self) -> str:
        """What a test bed's tool joins: its network, or the container holding the end of the robot's cable."""
        return self.network if self.cable is None else f"container:{self.plug}"

    def place(self) -> list[str]:
        """Its box's network, at the address its robot's cable knows, where it has one."""
        return ["--network", self.network,
                *([] if self.cable is None else ["--ip", wiring.solver_address(self.network)])]

    def cabling(self) -> list[list[str]]:
        """The solver's end of its robot's cable, if it has one."""
        if self.cable is None:
            return []
        return wiring.cabling(self.cable, (self.cable.solver,), local=wiring.solver_address(self.network),
                              remote=self.address)


class Trial:
    """`with Trial(case, seed, out_dir, robot=...) as trial:` waits for room and brings everything up. Then
    `trial.start_clock()` starts a clock that waits for a first word, and `trial.result()` is the world's result with
    the trial's verdict.

    `robot` is a lone case's (a match's file names its own). `players`, `images`, `logins` and `mounts` are by side.
    `camera`: None, as the case has it; False, none; a dict, a lone robot's camera option in the case's place. `link`:
    lay the robot's radio on each side's interfaces.

    The keeper removes what carries the trial's labels, so nothing here lists what was made."""

    def __init__(self, case_path: CaseArg | str | Path, seed: int, out_dir: Path, *, robot: str | None = None,
                 players: Mapping[str, str] | None = None, wire: bool | None = None, way_out: WayOut = WayOut(),
                 camera: bool | dict | None = None, link: bool = True,
                 first_word_s: float = FIRST_WORD_S, linger_s: float = LINGER_S,
                 limit_s: float | None = None, time_scale: float | None = None, disk_cap: int = DISK_CAP,
                 world_main: str | None = None, share: Share = Share(), images: Mapping[str, str] | None = None,
                 logins: Mapping[str, Sequence[str]] | None = None, mounts: Mapping[str, str | None] | None = None,
                 solver: str | None = None):
        from ..core.case import load_case
        from ..core.categories import has_camera
        from ..core.pairs import case_for
        from ..core.runner import HOUSE_LEVELS
        from ..kits.wire import has_wire, realtime

        self._case_arg = named = CaseArg.of(case_path)
        self.case_path = named.source  # as `load_case` takes it here
        self.case = named.inside()  # as the world's container finds it
        loaded = load_case(self.case_path)
        self.match, self.multi = loaded.match is not None, loaded.is_multi_robot
        if self.multi and robot not in (None, loaded.kit):
            raise ValueError(f"{loaded.id} specifies its own robots: it takes no other robot ({robot})")
        if not self.multi and robot is None:
            raise ValueError(f"{loaded.id} has one solver: its trial names its robot")
        self.robot = loaded.kit if self.multi else robot
        self.played = loaded if self.multi else case_for(loaded, robot)
        views = {view.robot.entity: view for view in self.played.sides()}
        players = {**dict.fromkeys(views, SOLVER), **(players or {})}
        if unknown := sorted(set(players) - set(views)) + sorted(
                {p for p in players.values() if p not in (SOLVER, TOOL) and p not in HOUSE_LEVELS}):
            raise ValueError(f"{loaded.id}: a side of {list(views)} is played by a solver ({SOLVER!r}), by the "
                             f"house at a level ({sorted(HOUSE_LEVELS)}) or by a tool attached by hand ({TOOL!r}): "
                             f"no {unknown}")
        if (self.multi or self.played.scripted) and (why := refusal(self.played, players)):
            raise ValueError(f"{loaded.id}: {why}")
        # The robots' computers, a scripted one's too: with any, the trial needs a paced stack
        self.computers = {r.entity: kit for r in self.played.robots if (kit := realtime(r.name)) is not None}
        self.tag = tag = uuid.uuid4().hex[:8]  # the trial's id on the keeper, and in its things' names
        self.sides = {name: Side(view.robot, players[name], tag, kit=self.computers.get(name), link=link,
                                 image=(images or {}).get(name), mount=(mounts or {}).get(name),
                                 logins=(logins or {}).get(name, ())) for name, view in views.items()}
        self.boxed = [side for side in self.sides.values() if side.boxed]
        self.tooled = [side for side in self.sides.values() if side.tooled]
        self.served = [*self.boxed, *self.tooled]
        if self.tooled and (not self.computers or self.multi):
            raise ValueError(f"{self.robot}'s {loaded.id}: only a lone robot with its own container has a test bed")
        self.wire = has_wire(self.robot) if wire is None else wire
        if self.multi and self.served and wire is None:
            silent = [side.name for side in self.served if not has_wire(side.robot)]
            if silent and len(silent) < len(self.served):
                raise ValueError(f"{loaded.id}: missing native interfaces for {silent}")
            self.wire = not silent
        self.seed, self.out_dir = seed, Path(out_dir).resolve()
        self.way_out, self.share = way_out, share
        self.solver = solver  # whose boxes' measured CPU and memory the keeper counts by
        self.first_word_s, self.linger_s = first_word_s, linger_s
        self.limit_s, self.time_scale = limit_s, time_scale
        self.disk_cap, self.world_main = disk_cap, world_main  # `disk_cap`: a robot's container's
        # the sides whose cameras the world draws, and a lone robot's camera option in its case's place
        self.cameras = tuple(name for name, view in views.items() if (has_camera(view) if camera is None else camera))
        self.camera_option = camera if isinstance(camera, dict) and camera else None
        self.world = f"rtb-world-{tag}"
        self.line: keeper.TrialLine | None = None  # its room, once it has it
        self.stack: Stack | None = None  # the real-time host's containers, of the boot under way
        self._watch = Watch(self._look_at_disks)  # a new one for each boot
        self.up = False  # its boxes may be used, and its result asked for
        self.running = False  # its clock runs
        self.judged = False  # its result is in, and stays `verdict`
        self.verdict: dict | None = None  # the result, or the void of a world that wrote none
        self.ended: Stopped | None = None  # how a world ended that wrote no result
        self.world_exit: int | None = None
        self._world_asked = 0.0
        self._left = False

    @property
    def realtime(self) -> bool:
        return bool(self.computers)

    @property
    def loans(self) -> list[login.Lent]:
        return [side.lent for side in self.boxed if side.lent is not None]

    def _tell(self, state: str, **said) -> None:
        """Add a move of the trial's life to its `events.jsonl`: `admitted` (it has room), `booting` (`n`, each time),
        `held` (all is up, and the clock waits for a first word), `running`, `judged`, `gone`. The world adds the tasks
        after the first."""
        lifeline.append(self.out_dir, "trial", state, **said)

    def _run(self) -> None:
        self.running = True
        self._tell("running", k=1)

    def _in_turn(self, called: str) -> None:
        if not self.up:
            raise RuntimeError(f"{called}: refused, as the trial in {self.out_dir} is not up")

    # ------------------------------------------------------------------------------------------------ the world's words
    def world_tasks(self, side: str) -> str:
        return f"{WORLD_BOX}{_end(side)}/{TASKS}"

    def serve_argv(self) -> list[str]:
        """The world's command line, after `python -m rtb.trial`. On the real-time host a wire binds nothing (the robot's
        container serves it) and only marks its side's cut."""
        def host(side: Side) -> str:
            return f"@{side.subnet}" if self.multi and side.kit is None else "0.0.0.0"

        by_side = [*(("--tasks", side, self.world_tasks(side.name)) for side in self.served),
                   *(("--wire", side, host(side)) for side in self.served if self.wire),
                   *(("--house", side, side.player) for side in self.sides.values() if not side.served)]
        return [self.case, *([] if self.multi else ["--robot", self._robot_inside()]), "--seed", str(self.seed),
                *(arg for option, side, value in by_side for arg in (option, f"{side.name}={value}")),
                "--run-dir", "/out", "--first-word-s", str(self.first_word_s), "--linger-s", str(self.linger_s),
                *self._camera_option(), *timing_args(self.limit_s, self.time_scale)]

    def _camera_option(self) -> list[str]:
        from ..robots import sheet_for

        if self.camera_option is not None:
            return ["--robot-opt", f"camera={json.dumps(self.camera_option)}"]
        if self.cameras:
            return []
        if self.match and not self.realtime:  # a kit with no camera takes no such option
            sheet = sheet_for(self.robot)
            return ["--robot-opt", "camera=false"] if sheet is not None and sheet.cameras else []
        return ["--robot-opt", "camera=false"]

    def _robot_inside(self) -> str:
        """The robot as the world's container finds it: its name, or where its folder is there."""
        import hashlib

        from ..core.case_arg import CONTENT_MOUNT, in_image
        from ..core.world import REPO

        if not Path(self.robot).exists():
            return self.robot
        folder = Path(self.robot).resolve()
        # the external case's package may mount it already
        if not self._case_arg.in_repository:
            for rel, file in self._case_arg.package()[1].items():
                if file.resolve() == folder:
                    return f"{CONTENT_MOUNT}/{self._case_arg.digest()}/{rel}"
        if in_image(folder):
            return folder.relative_to(REPO).as_posix()
        return f"{CONTENT_MOUNT}/robot-{hashlib.sha256(str(folder).encode('utf-8')).hexdigest()[:12]}"

    def _case_mounts(self) -> list[str]:
        mounts = list(self._case_arg.docker_mount())
        if (inside := self._robot_inside()).startswith("/rtb-content/robot-"):
            mounts += ["-v", f"{Path(self.robot).resolve()}:{inside}:ro"]
        return mounts

    def _box_mounts(self) -> list[str]:
        return [arg for side in self.served
                for arg in ("--mount", f"type=volume,source={side.volume},target={WORLD_BOX}{side.end}")]

    def _world_network_args(self) -> list[str]:
        """The networks of the robots that the world steps itself."""
        args = [arg for side in self.sides.values() if side.kit is None for arg in ("--network", side.network)]
        if self.multi and args:
            args.extend(("--sysctl", "net.ipv4.ip_forward=0"))
        return args or ["--network", "none"]

    def _camera_args(self) -> list[str]:
        """Which renderer the cameras draw with: that of the GPU the keeper gave, started if none runs."""
        from ..render.start import world_args

        return world_args(self.line.device or gpus.chosen()) if self.cameras else []

    def ask(self) -> keeper.Ask:
        solver = self.solver if self.served else None
        if self.played.roster is not None or self.played.scripted:
            return ask_roster(self.played, boxes={side.name: self.share for side in self.served}, cameras=self.cameras,
                              option=self.camera_option, solver=solver)
        kit = next(iter(self.computers.values()), None)
        return ask_of(kit, self.robot if kit is None else kit.image, world=self.played.sides()[0].world,
                      robots=len(self.sides), renderers=len(self.cameras),
                      cameras=CameraAsk.of(self.played, self.camera_option) if self.cameras else None,
                      boxes=(self.share,) * len(self.served), solver=solver)

    # ------------------------------------------------------------------------------------------------ the start
    def __enter__(self) -> Trial:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        clear(self.out_dir)  # an earlier world's words would say this one is ready, or how it ended
        record.prepare(self.out_dir, tuple(self.sides))  # before any of its containers, which run as root
        try:
            if self.cameras:  # rendered before the trial holds any room
                prepare_camera(self.case_path, self.seed)
            self.line = keeper.TrialLine(self.tag, self.ask())  # waits for room: nothing is made before it
            self._tell("admitted", keeper=self.line.keeper, trial=self.tag, kind=self.line.ask.kind)
            if self.realtime:
                self._enter_realtime()
            else:
                self._enter_stepped()
            self.up = True
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _enter_stepped(self) -> None:
        """A world that steps its robots itself. Its clock waits for a first word, and its boxes start when asked
        for."""
        from .stack import models_args

        self._tell("booting", n=1)
        self.line.boot()
        drawn = self._camera_args()  # first: a GPU with no room is the machine's fault, before anything is made
        self._make_networks()
        self._make_box_volumes()
        docker_cli.run_container(self.world, *self.line.labels(WORLD), *self.line.cpus(WORLD),
                                 *self._world_network_args(), *self._box_mounts(), *self._case_mounts(),
                                 *models_args(), "-v", f"{self.out_dir}:/out", *drawn, "--entrypoint",
                                 WORLD_PYTHON, IMAGES["world"], *WORLD_MAIN, *self.serve_argv())
        self._connect_world()
        self._wait_ready()
        self.line.up()
        self._start_proxies()
        self._watch.start()
        self._tell("held")
        if not self.served:
            self._run()

    def _enter_realtime(self) -> None:
        """Set everything up in the robots' boot, while the world holds its ready line. A boot that fails, before any
        solver has seen a robot, is tried once more with new containers; its files are kept in `boot-1`."""
        from ..hosts.realtime.boots import boot_tries

        self._camera_args()  # first: a GPU with no room is the machine's fault, before anything is made
        self._make_box_volumes()
        boot_tries(self.out_dir, self._boot, self._tear_down)
        self._run()  # from the world's ready line, for every side
        self.line.up()  # and the keeper moves the world to the worlds' cores

    def _boot(self, n: int) -> None:
        from .stack import Stack

        self._tell("booting", n=n)
        self._make_networks()
        # A scripted peer has a computer and a device volume, but no solver or network
        self.stack = Stack(self.computers, self.out_dir,
                           [*([self.world_main] if self.world_main else WORLD_MAIN), *self.serve_argv()],
                           renderers=len(self.cameras), line=self.line,
                           networks={side.name: side.network for side in self.sides.values()},
                           world_network_args=self._world_network_args(),
                           world_args=[*self._box_mounts(), *self._case_mounts(), "-e", f"{HOLD}=1"])
        self.world = self.stack.world_name
        self.stack.start()
        try:
            self._set_up_realtime()
        except (subprocess.CalledProcessError, RuntimeError) as failed:
            try:
                self._wait_ready(BOOT_GONE_S)  # raises `BootFailed`, if that's why
            except TimeoutError:
                pass
            if isinstance(failed, MachineUnready):
                raise
            said = failed.stderr if isinstance(failed, subprocess.CalledProcessError) else ""
            raise RuntimeError(f"the trial's setup in the robot's boot failed: {failed} {said}") from failed
        self._wait_ready(REALTIME_READY_S)

    def _set_up_realtime(self) -> None:
        """All that must be there before the clock starts, and then the word that lets it."""
        self._connect_world()
        for side in self.sides.values():
            if side.kit is None:
                continue
            robot = self.stack.robot_names[side.name]
            side.address, _ = wiring.address_on(robot, side.network)
            if not side.address:
                raise RuntimeError(f"the robot's container {robot} has no address on its network {side.network}")
            plug = () if side.cable is None else wiring.cabling(
                side.cable, side.cable.robot, local=side.address, remote=wiring.solver_address(side.network))
            self._shape(robot, side, plug=plug)
        self._start_proxies()
        for side in self.boxed:
            self._start_box(side)
        self._watch.start()
        for side in self.boxed:
            if side.kit is not None and side.kit.login:
                self._give_login(side, side.box)
        for side in self.tooled:
            if side.cable is not None:
                self._plug_in(side)
            if side.kit.login:  # on the box's volume, where the tool's container finds it
                self._give_login(side, self.world, f"{WORLD_BOX}{side.end}/{LOGIN_KEYS}", umask="022")
        (self.out_dir / AGENT_SET).write_text("", encoding="ascii")

    def _tear_down(self, failed: BootFailed) -> None:
        """Remove a failed boot's containers and networks, but not a fenced proxy and its network, which the next boot
        keeps."""
        self._stop_watching()
        self.stack.stop()
        self.stack = None
        self._remove([name for side in self.sides.values() for name in (
            side.box, side.cutter, side.plug, *(() if side.fenced else (side.proxy, side.network)))])
        for side in self.sides.values():
            side.started = False

    def _stop_watching(self) -> None:
        """End a failed boot's watch. The next boot's carries on only its slowest look."""
        self._watch.stop()
        self._watch = Watch(self._look_at_disks, slowest=self._watch.slowest)

    def _remove(self, only: list[str] | None = None) -> None:
        """Have the keeper remove `only` these of the trial's things, or all. What it can't is said, and a failed
        boot's is asked for again at the trial's end."""
        try:
            _, left = self.line.remove(only, timeout_s=REMOVE_S)
        except RuntimeError as why:
            left = [str(why)]
        if left:
            report = f"the keeper could not remove all of the trial's things: {'; '.join(left)}\n"
            with open(self._teardown_log(), "a", encoding="utf-8") as f:
                f.write(report)
            say(report)

    # ------------------------------------------------------------------------------------------------ its parts
    def _aside(self) -> list[str]:
        """The labels and cores of a container run for a moment beside the trial's: it goes with the trial."""
        return [*self.line.labels(OTHER), *self.line.cpus(OTHER)]

    def _make_networks(self) -> None:
        for side in self.sides.values():
            if side.fenced:
                continue
            subnets.make_network(side.network, labels=self.line.labels(OTHER))
            if side.kit is None:
                side.subnet = docker_cli.docker("network", "inspect", "-f", "{{(index .IPAM.Config 0).Subnet}}",
                                                side.network)

    def _make_box_volumes(self) -> None:
        """The boxes' volumes, in memory: a box and its world share only a socket and a login's keys."""
        for side in self.served:
            docker_cli.docker("volume", "create", "--driver", "local", "--opt", "type=tmpfs", "--opt", "device=tmpfs",
                              "--opt", "o=size=16m,mode=0755", "--label", f"{LABEL}={side.volume}",
                              *self.line.labels(OTHER), side.volume)

    def _connect_world(self) -> None:
        """Fence the world's interfaces before any client can reach them, and learn its address on each."""
        from ..kits.wire import world_ros

        inside = [side for side in self.sides.values() if side.kit is None]
        for side in inside:
            side.address, _ = wiring.address_on(self.world, side.network)
        if not self.multi:
            for side in inside:
                self._shape(self.world, side)
        elif inside:
            interfaces = {side.name: wiring.interface_on(self.world, side.network) for side in inside}
            ros = next((side.name for side in self.served if world_ros(side.robot)), None)
            rules = wiring.world_rules(interfaces, {side.name: side.address for side in inside}, ros)
            wiring.beside(self.world, [["iptables", *rule] for rule in rules], *self._aside(), image="proxy")
            for side in inside:
                self._shape(self.world, side, interfaces[side.name])

    def _shape(self, container: str, side: Side, dev: str = "eth0", *, plug=()) -> None:
        """Lay a side's radio and its cable's end (`plug`) on a container's interface. A container beside it does so:
        the container itself never holds the capability to change them."""
        wiring.beside(container, [*wiring.laying(side.link, side.stream, dev), *plug], *self._aside())

    def _start_proxies(self) -> None:
        for side in self.served if self.way_out.proxied else ():
            if not side.fenced:
                wiring.start_proxy(side.proxy, side.network, self.way_out, *self._aside())
                wiring.fence(side.proxy, self.way_out, *self._aside())
                side.fenced = True

    def _start_box(self, side: Side) -> None:
        """Start a side's box, idle until its solver's command is run in it, with its radio, its cutter waiting and its
        solver's logins, which are lent here, before any clock starts."""
        side.started = True
        boxes.start(side.box, side.image, *side.place(), *self._box_args(side), *self._box_labels(side, sampled=True),
                    *self._env(side), mount=side.mount)
        link = [*wiring.laying(side.link, side.stream), *side.cabling()]
        if side.kit is not None:
            self._cut(side).start(side.box, side.network, side.proxy if self.way_out.proxied else None,
                                  *self._aside(), first=link)
        else:
            wiring.beside(side.box, link, *self._aside())
        side.lent = login.lend(side.logins, side.box)

    def _plug_in(self, side: Side) -> None:
        """Hold the solver's end of a robot's cable in an idle container, whose network a test bed's tool joins."""
        docker_cli.run_container(side.plug, *self._aside(), *side.place(), "--cap-drop", "ALL",
                                 "--entrypoint", "sleep", IMAGES["world"], "infinity")
        self._shape(side.plug, side, plug=side.cabling())

    def _give_login(self, side: Side, to: str, directory: str = "~/.ssh", umask: str = "077") -> None:
        boxes.give_login(self.stack.robot_names[side.name], side.address, side.kit.login, to, directory, umask)

    def _box_args(self, side: Side) -> list[str]:
        return boxes.args(self.share, side.volume)

    def _env(self, side: Side) -> list[str]:
        return boxes.environment(side.host, side.cable, self.way_out)

    def _samples_under(self) -> str:
        return self.tag if self.stack is None else self.stack.tag

    def _box_labels(self, side: Side, sampled: bool = False) -> list[str]:
        """The labels that make a container this trial's box, and its cores. For the trial's own box (`sampled`) they
        also name the file its cgroup is sampled into. The gate expects that file, so it is made now."""
        sample = None
        if sampled:
            sample = (record.side(Path(self._samples_under()), side.name) / AGENT_CPU).as_posix()
            (self.line.folder / sample).parent.mkdir(parents=True, exist_ok=True)
            (self.line.folder / sample).touch()
        return [*self.line.labels(BOX, sample), *self.line.cpus(BOX)]

    def _wait_ready(self, timeout_s: float = READY_TIMEOUT_S) -> None:
        """Wait for the world's ready line. A world that stopped first raises why. One that isn't ready in time is the
        machine's fault only if Docker says its memory ran out."""
        deadline, ask_docker = time.monotonic() + timeout_s, 0.0
        while time.monotonic() < deadline:
            if (record.world(self.out_dir) / READY).exists():
                return
            if time.monotonic() >= ask_docker:
                ask_docker = time.monotonic() + START_LOOK_S
                if isinstance(seen := self._look_at_world(), Stopped):
                    raise seen.start_error(docker_cli.logs(self.world))
            time.sleep(READY_LOOK_S)
        match self._look_at_world():
            case Stopped() as stopped:
                raise stopped.start_error(docker_cli.logs(self.world))
            case ending.Running(oom_killed=True):
                raise WorldKilled(killed_why(f"it was ready, which it wasn't in {timeout_s:g} s"))
        raise TimeoutError(f"the world was not ready in {timeout_s:g} s")

    def _look_at_world(self) -> ending.Running | Stopped | None:
        if (seen := docker_cli.state(self.world)) is None:
            return None
        running, exit_code, oom_killed = seen
        return ending.Running(oom_killed) if running else Stopped.of(self.out_dir, exit_code, oom_killed)

    # ------------------------------------------------------------------------------------------------ in its turn
    def box(self, side: str = "robot") -> str:
        self._in_turn("box")
        its = self.sides.get(side)
        if its is None or not its.boxed:
            raise ValueError(f"side {side!r} has no box: {'no such side' if its is None else its.player} plays it")
        if not its.started:
            self._start_box(its)
        return its.box

    def start_clock(self) -> None:
        """Say the first word, from inside the world's container, if its clock waits for one."""
        self._in_turn("start_clock")
        if not self.running:
            docker_cli.docker("exec", "-e", f"{TASKS_ENV}={self.world_tasks(self.served[0].name)}", self.world,
                              WORLD_PYTHON, "/rtb/rtb/box/rtb_task.py", '{"op": "start"}', timeout=30.0)
            self._run()

    def run(self, command: list[str], *, side: str = "robot", stdin: str | None = None, env: dict | None = None,
            timeout_s: float = 600.0) -> subprocess.CompletedProcess:
        """Run `command` in a side's box and wait for it: a test's or a probe's. A solver runs by rtb/box/solver.py."""
        box = self.box(side)
        extra = [arg for k, v in (env or {}).items() for arg in ("-e", f"{k}={v}")]
        done = subprocess.run(["docker", "exec", "-i", "-w", WORK, *extra, box, *command],  # bytes in: a text
                              input=None if stdin is None else stdin.encode("utf-8"),  # pipe on Windows writes CRLF
                              capture_output=True, timeout=timeout_s, **APART)
        return subprocess.CompletedProcess(done.args, done.returncode, done.stdout.decode("utf-8", "replace"),
                                           done.stderr.decode("utf-8", "replace"))

    def attach_command(self) -> list[str]:
        """A test bed's `docker run` for a tool's container, with all that a solver's box has and the trial's labels.
        With no command, RTB's own image runs a shell."""
        self._in_turn("attach_command")
        side = self.tooled[0]
        return ["docker", "run", "--rm", "-it", "--network", side.tool_network,
                *self._box_args(side), *self._box_labels(side), *self._env(side), side.image]

    def stop(self) -> None:
        """Stop the trial as its owner, not as a solver's close. The world still writes its result, with
        `stopped_by`."""
        self._in_turn("stop")
        docker_cli.docker("kill", "--signal", "TERM", self.world, check=False, timeout=STEP_S)

    def over(self) -> bool:
        """Whether the world is done with the solvers: nothing they do counts any more."""
        if (record.world(self.out_dir) / RESULT).exists():
            return True
        if time.monotonic() < self._world_asked + RESULT_LOOK_S:
            return False
        self._world_asked = time.monotonic()
        return isinstance(self._look_at_world(), Stopped)

    # ------------------------------------------------------------------------------------------------ the watch
    def _look_at_disks(self, watch: Watch) -> None:
        """The verdict by one look at what each container wrote and what Docker's disk has free. A container past its
        cap, or with more files than Docker can count in a look, is stopped: the solver's failure, or a void on a robot
        no solver logs in to, whose own programs wrote it. Docker's disk short with none past its cap is the
        machine's."""
        robots = {} if self.stack is None else {name: self.sides.get(r) for r, name in self.stack.robot_names.items()}
        agents = [side.box for side in self.sides.values() if side.started]
        caps = {**dict.fromkeys(robots, self.disk_cap), **dict.fromkeys(agents, self.share.disk_bytes)}
        # not one stopped already: walking its files again could only hang
        looked = keeper.disk(self.line.trial, {name: cap for name, cap in caps.items() if name not in watch.capped},
                             watch.want_exact)
        past = {name: {"why": "had more files of its own than Docker could count in a look, or removed them as it "
                              "counted, so its writes couldn't be held to its cap: stopped"}
                for name in looked["uncounted"]}
        past |= {name: {"why": f"wrote {size / 2**30:.2f} GiB of its own, past the {caps[name] / 2**30:g} GiB it may: "
                               "stopped", "bytes": size, "cap": caps[name]}
                 for name, size in looked["sizes"].items() if size > caps[name]}
        for name, found in past.items():
            docker_cli.docker("kill", name, check=False)
            role, voids = "agent", False
            if name in robots:
                side = robots[name]
                role, voids = "robot", not (side is not None and side.served and side.kit.login)
            found["why"] = f"the {role}'s container {found['why']}"
            watch.capped_by(name, {"failure": "disk_cap", "container": role, "name": name, **found}, voids=voids)
            if voids:
                return
        free, drive = looked["free"], docker_cli.desktop_drive_free()  # on Windows, Docker's disk grows on this drive
        if free is None:
            raise RuntimeError("the keeper could not read what is free on Docker's disk")
        free = free if drive is None else min(free, drive)
        if free < HOST_DISK_MIN_GB * 2**30 and not watch.capped:
            for name in agents:  # the run is void, and they'd go on filling the disk
                docker_cli.docker("kill", name, check=False)
            watch.void_by({"failure": "host_disk_short", "bytes_free": free,
                           "why": f"Docker's disk had {free / 2**30:.2f} GiB free, under the {HOST_DISK_MIN_GB:g} GiB "
                                  f"it must keep, with no container of the episode past its cap: the machine's"})

    # ------------------------------------------------------------------------------------------------ the verdict
    def result(self, wait_s: float = 60.0) -> dict | None:
        """The world's result with the trial's verdict, or None while there is none within `wait_s`.

        A world that stopped with no result (`ended`) is a void only when its memory ran out or its container was
        removed, which no solver can do, and not when it crashed, which one may have caused. A judging that fails
        (`Unjudged`) can be asked again; a verdict is kept."""
        if self.judged:
            return self.verdict
        self._in_turn("result")
        path = record.world(self.out_dir) / RESULT
        deadline, ask_docker = time.monotonic() + wait_s, time.monotonic() + RESULT_LOOK_S
        while not path.exists() and time.monotonic() < deadline:
            if time.monotonic() >= ask_docker:  # a stopped world will never write one
                ask_docker = time.monotonic() + RESULT_LOOK_S
                if isinstance(self._look_at_world(), Stopped):
                    break
            stopping.sleep(0.2)
        world = None if path.exists() else self._look_at_world()
        if not path.exists():  # still: it may have come as Docker was asked
            self.ended = world if isinstance(world, Stopped) else None
            void = self._watch.void
            if void is None and isinstance(world, Stopped) and world.gone:
                void = {"failure": WorldGone.failure, "why": gone_why("it wrote a result")}
            if void is None and world is not None and world.oom_killed:
                void = {"failure": WorldKilled.failure, "why": killed_why("it wrote a result")}
            self.verdict = None if void is None else {"void": void}
            return self.verdict
        result = json.loads(path.read_text(encoding="utf-8"))
        try:
            self.verdict = self._judge(dict(result))
        except Exception as e:
            raise Unjudged(e, result, self._watch.void, self._watch.scored) from e
        self.judged, self.up = True, False
        if not self.running:  # a solver gave the first word itself
            self._run()
        self._tell("judged", **({"void": self.verdict["void"]["failure"]} if "void" in self.verdict else {}))
        return self.verdict

    def _judge(self, result: dict) -> dict:
        # a side with no box has nothing to cut off, and one with no computer is cut by its world
        delays = {side.name: self._judge_cut(side) for side in self.boxed if side.kit is not None}
        void, scored, slowest = self._watch.judge()
        result.update(disk_look_s=slowest, scored=scored,
                      **({"cut_delay_s": delays if self.multi else delays["robot"]} if delays else {}))
        result["compute"], killed = self._compute()
        void = void or killed
        return result if void is None else {**result, "void": void}

    def _cut(self, side: Side) -> wiring.Cut:
        return wiring.Cut(side.cutter, self.out_dir / cut_of(side.name), self.out_dir / f"{CUT_DONE}{side.end}",
                          f"side {side.name}: " if self.multi else "")

    def _judge_cut(self, side: Side) -> float | None:
        """The delay of one side's cut; one that was missed voids the trial."""
        cut = self._cut(side)
        if self.wire and wiring.boot_time(cut.mark) is None:
            raise RuntimeError(f"the world wrote its result with no cut marked in {cut.mark}: {cut.whose}its wire was "
                               "never cut")
        delay, void = cut.judge(record.machine(self.out_dir) / f"cut{side.end}.json")
        if void is not None:
            self._watch.void_by(void)
        return delay

    def _compute(self) -> tuple[dict, dict | None]:
        """What each box used each second from the world's ready line, and the void if the kernel killed in a box under
        its own limit (`memory_killed`)."""
        from ..hosts.realtime import gate

        machine, ready = record.machine(self.out_dir), record.world(self.out_dir) / READY
        self.line.keep(machine, self._samples_under())
        zero_s = ready.stat().st_mtime if ready.exists() else None
        found = {side.name: gate.compute(record.side(machine, side.name), zero_s) for side in self.boxed}
        void = next((void for _, void in found.values() if void is not None), None)
        blocks = {side: blocks for side, (blocks, _) in found.items()}
        return (blocks if self.multi else blocks.get("robot", {})), void

    # ------------------------------------------------------------------------------------------------ the end
    def __exit__(self, *exc) -> None:
        """End the trial. Every step runs whether or not one before it failed (`teardown.log`), and no signal cuts it
        short. If this process is killed, the keeper hears its line close and removes the trial's things itself."""
        with shielded():  # before anything: a signal ahead of it would leave it all behind
            if self._left:
                return
            self._left, self.up = True, False
            try:
                if self.line is None:  # it never had room, so it made nothing
                    return
                for step in (self._end_programs, self._give_back, self._let_world_close, self._keep_world_log,
                             self._keep_fragments, self._keep_proxy_logs, self._watch.end, self._keep_works,
                             self._say_what, self._stop_stack, self._let_go_of_networks, self._remove,
                             self._own_record, self._keep_measured, self.line.close):
                    run_step(step, self._teardown_log())
            finally:
                self._tell("gone")

    def _teardown_log(self) -> Path:
        log = record.machine(self.out_dir) / "teardown.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        return log

    def _end_programs(self) -> None:
        """End what a solver left running: it must not write to `/work` or call out while the trial is kept and
        removed."""
        failed = [f"{side.box}: {why}" for side in self.boxed
                  if side.started and (why := end_programs(side.box)) is not None]
        if failed:
            raise RuntimeError("; ".join(failed))  # said, and kept in teardown.log (`run_step`)

    def _give_back(self) -> None:
        """Give back each box's logins once more, now that nothing runs in it: a program left running may have refreshed
        one after the solver's run gave it back, which spends the copy this machine holds."""
        for side in self.boxed:
            if side.lent is not None:
                side.given_back = login.give_back(side.lent)

    def _let_world_close(self) -> None:
        """Stop a world that has written its result, and wait: removed at once, it would lose its cameras' last
        frames."""
        if not (record.world(self.out_dir) / RESULT).exists():
            return
        try:
            docker_cli.docker("stop", "-t", f"{CLOSE_TIMEOUT_S:g}", self.world, check=False,
                              timeout=CLOSE_TIMEOUT_S + STEP_S)
            code = docker_cli.docker("wait", self.world, check=False, timeout=STEP_S)
        except subprocess.TimeoutExpired:
            return
        self.world_exit = int(code) if code.isdigit() and int(code) < 128 else None  # 137: killed, not ended

    def _keep_world_log(self) -> None:
        if not self.realtime:  # else the stack keeps it: it knows whether its world was made
            self._keep_log(self.world, record.world(self.out_dir) / "world.log")

    def _keep_proxy_logs(self) -> None:
        for side in self.served:
            if side.fenced:
                self._keep_log(side.proxy, record.solver(self.out_dir, side.name) / "proxy.log")

    def _keep_log(self, container: str, file: Path) -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(docker_cli.logs(container), encoding="utf-8")

    def _keep_fragments(self) -> None:
        for side in self.boxed:
            if side.started:
                side.fragments = _reassembled(side.box)

    def _keep_works(self) -> None:
        for side in self.boxed:
            if side.started:
                boxes.keep_work_bounded(side.box, record.solver(self.out_dir, side.name), work_dir=WORK,
                                        max_bytes=WORK_KEEP_BYTES, timeout_s=WORK_KEEP_S)

    def _say_what(self) -> None:
        """Tell the keeper what the trial came to, which it counts its kind by."""
        self.line.ended(*evidence.completion(self.verdict, None if self.stack is None else self.stack.what()))

    def _stop_stack(self) -> None:
        if self.stack is not None:
            self.stack.stop()

    def _let_go_of_networks(self) -> None:
        """Take a tool its user started off the network, so the network can go. The tool is theirs, and stays."""
        for side in self.tooled:
            for name in set(self._on_network(side)) - {side.proxy}:
                say(f"{name} is still on the trial's network {side.network}: taken off it (it keeps running)")
                docker_cli.docker("network", "disconnect", "-f", side.network, name, check=False, timeout=STEP_S)

    def _on_network(self, side: Side) -> list[str]:
        try:
            return docker_cli.docker("network", "inspect", "-f", "{{range .Containers}}{{.Name}} {{end}}",
                                     side.network, check=False, timeout=STEP_S).split()
        except subprocess.TimeoutExpired:
            return []

    def _own_record(self) -> None:
        """Hand the record to who ran the trial: its containers wrote it as root."""
        user = getattr(os, "getuid", int)()  # Windows has none, and gives its files to who runs Docker
        if user and any(p.lstat().st_uid != user for p in self.out_dir.rglob("*")):
            docker_cli.docker("run", "--rm", "--network", "none", "-v", f"{self.out_dir.resolve()}:/record",
                              "--entrypoint", "chown", IMAGES["world"], "-R", f"{user}:{os.getgid()}", "/record",
                              timeout=STEP_S)

    def _keep_measured(self) -> None:
        """After its containers went, for their samplers' last lines."""
        for under in {self.tag, self._samples_under()}:
            self.line.keep(record.machine(self.out_dir), under)
