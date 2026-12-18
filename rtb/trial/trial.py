"""A trial: one world, its robots, a box for each solver and a link for each box, on one machine,
from the room its keeper gives it to the last thing it made being removed.

**Its parts.** They are one thing with different parts, not different classes (`Trial`):

- **The world** (docker/world.Dockerfile): `python -m rtb.trial` for the case and seed (rtb/trial/world.py), with the physics, the
  device models, the referee and the recorder, writing its result and the cameras' pictures into the trial's folder,
  which only it mounts. What it prints is kept beside the result (`world.log`).
- **A robot for each side:** a lone case's one (`robot`), a match's two (`a`, `b`). A robot with a computer of its
  own has a container that runs that computer's
  programs, on a private network of its own, with the world on none (rtb/trial/stack.py's `Stack`). A robot with
  none (the Crazyflie) is stepped in its world, which is then on each side's network itself, serving that robot's
  radio there and nothing else of its own.
- **Who plays each side** (`players`): a solver in a box (`SOLVER`), the house at one of its levels with no box
  (rtb/core/runner.py's `HOUSE_LEVELS`: the world drives that robot itself, rtb/core/bridge.py), or nobody of RTB's
  (`TOOL`: a test bed, for a tool its user attaches by hand, `attach_command`).
- **A box for each solver** (rtb/box/): a container from the solver's image on its own robot's network and no
  other, with its share of the machine (`share`), its task channel on a volume of its own (rtb/core/channel.py),
  `rtb-task` in its path, `/work`, and its way out (`way_out`: a proxy beside it that logs what it asks for and
  refuses private addresses, rtb/box/network.py). It has a limit on its processes (`BOX_PIDS`) and no log; it holds
  no `NET_RAW`, so even a root of its image sends no frame of its own making, and a match's holds no capability. A
  robot with a login gives the box its key (`Realtime.login`), and the box's user is lent the logins its solver names
  (`logins`, rtb/box/login.py) as the box starts, before any clock.
- **A link for each box:** the robot's modelled radio (`kits.wire.link`: delay, jitter, loss, rate), laid from a
  helper container on the robot's side and the box's, and the cut: a container in the box's network namespace
  (`CUTTER`) that waits for the world's mark that this side's part is over and takes the box's interface on the
  robot's network down. Nothing then crosses between box and robot, IPv6 and a root's raw frames included, as when
  an owner's laptop leaves the robot's Wi-Fi; the robot's own network stays up.

**Its network.** Every network is made by `make_network`: `--internal`, with no address for Docker's machine, on a
subnet of RTB's own range (rtb/box/subnets.py). A box is on exactly one robot's, so a match's sides have no route to
each other; each side's proxy refuses private addresses, which keeps them apart through it too. Off the real-time
host a match's world is on both sides' networks: it forwards nothing (`net.ipv4.ip_forward=0`) and drops what arrives
on one side's interface for another address (`world_rules`).

**Its life** (rtb/trial/life.py): `Admitted`, `Booting(n)`, `Held`, `Running(k)`, `Settling`, `Judged`, `Gone`,
moved by its `Life` alone and written to its `events.jsonl`. It starts when the machine's keeper has room for all of
it (`ask`: rtb/keeper/); everything it makes in Docker carries the trial's labels, by which the keeper puts each
container on its cores, samples each box and removes it all, at the trial's end or whenever its owner's process is
gone. A boot that fails, before any solver has seen the robot, is tried once more with new containers
(rtb/hosts/realtime/boots.py). On the real-time host every box is set in the robots' boot, while the world holds its
ready line (`HOLD`, `AGENT_SET`): none of that is on a solver's clock, which starts at the ready line for every side.
Elsewhere the world's clock waits for a first word, which the trial gives once every box is up (`start_clock`).

**Its verdict** (`result`): the world's result, and beside it each side's cut (its delay, from the world's mark to the
interface's going down, both on the machine's boot clock: past `CUT_WAIT_S`, a cutter not heard from, or an interface
that wouldn't go down, voids the trial, `cut_missed`); the watch over each box's and robot's own writes
(rtb/trial/watch.py: a container past its cap is stopped, which is the solver's failure, scored, or a void on a robot
no solver logs in to; Docker's disk short with no container past its cap is the machine's, `host_disk_short`); and
what each box used each second (`compute`). Either side's void voids a match.

**Its end** (`__exit__`): every step to its end, each whether or not the one before it failed, every Docker command of
it bounded, and no signal cuts it short (rtb/hosts/teardown.py): the world closed and its logs kept, each box's
`/work` and each proxy's log kept, the keeper told what the trial came to, then everything it made removed by the
keeper.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from .. import record
from ..box import login, subnets
from ..box.network import (
    HOME_CONFIG,
    HOST_NAME,
    REACH_CONFIG,
    WayOut,
    anti_collusion_files,
    fence_rules,
    host_address,
    reach_files,
    resolver_upstreams,
)
from ..box.share import Share
from ..box.solver import END_S, WORK, WORK_KEEP_BYTES, end_programs
from ..core import ending, stopping
from ..core.case_arg import CaseArg
from ..core.channel import ENV as TASKS_ENV
from ..core.ending import (
    READY,
    RESULT,
    MachineUnready,
    Stopped,
    WorldGone,
    WorldKilled,
    clear,
    gone_why,
    killed_why,
)
from ..hosts import docker_cli, gpus
from ..hosts.docker_cli import APART, HOST_DISK_MIN_GB, LABEL, STEP_S
from ..hosts.realtime import AGENT_SET, BOOTED, CUT_DONE, HOLD, cut_of, evidence, volume_of
from ..hosts.realtime.asks import DISK_CAP, CameraAsk, ask_of, ask_roster
from ..hosts.realtime.cgsample import AGENT_CPU
from ..hosts.teardown import run_step, say, shielded
from ..install import images as _images
from ..keeper import client as keeper
from ..keeper.target import What
from ..keeper.wire import BOX, OTHER, WORLD
from ..moves import no_move, refused
from . import life as L
from .watch import Watch

if TYPE_CHECKING:
    from .stack import Stack

# The images, by the names this process runs them under (rtb/install/images.py): `rtb-<name>{TAG}:<tree>`, the tree being
# the fingerprint of the files this process started on, so each name says which code its image holds, and two checkouts
# on one Docker never replace each other's. `RTB_SEAL_TAG` still adds its suffix, as it did when it was all that kept
# them apart; nothing needs it now. ctrl reads `IMAGES` here.
TAG = _images.TAG
IMAGES = {name: _images.ref(name) for name in _images.SEAL}
# The robot computers' own images (docker/<name>.Dockerfile), each run beside the world's as the robot's container: `build` makes one when it is named or when the robot's kit declares it, so a build of
# the world's images alone never builds them. The Microduck's and LeKiwi's bases take their programs from the world's
# base, built first (docker/microduck.Dockerfile).
ROBOT_IMAGES = {name: _images.ref(name) for name in _images.ROBOTS}
FROM_WORLD = _images.FROM_WORLD  # robot images whose bases are built from the world's base
# The world's bridge (rtb/core/bridge.py) is the world's own, in its container and nowhere else: a lockstep world's on
# its loopback, at a port no product's own protocol uses (LeKiwi's host takes 5555 and 5556; a match's second side, the
# next), and a real-time host's world's a socket in a folder of its own. A solver's way to it is its task channel
# (rtb/core/channel.py), a socket on the box's volume: `tasks` there, which the world has at WORLD_BOX and the box at
# BOX_RUN. A test bed's login's keys wait on the same volume (`LOGIN_KEYS`).
FIRST_REQUEST_TIMEOUT_S = 120.0  # a lockstep world's clock waits this long for its first request, or ends unconnected
LINGER_S = 900.0  # the world keeps answering "over" until its solver exits; the trial then stops it
# After its result a world lingers, answering "over" to a solver still at work, until its trial ends that (SIGTERM)
# once the solver has exited. It then closes its plant: the camera's thread (up to 10 s), which records the last
# frames. A world not gone this long after the signal is killed.
CLOSE_TIMEOUT_S = 30.0
BRIDGE_PORT = 7555
BRIDGE_ENDPOINT = f"tcp://127.0.0.1:{BRIDGE_PORT}"
WORLD_BOX = "/run/rtb-box"  # the box's volume in the world's container (a match's: `-<side>` after it)
BOX_RUN = "/run/rtb"  # and in the box
TASKS = "tasks"  # the task channel's socket there
BOX_TASKS = f"{BOX_RUN}/{TASKS}"  # as a solver finds it (`RTB_TASKS`)
TASK_COMMAND = "/usr/local/bin/rtb-task"  # the channel's command, put into every box (rtb/box/rtb_task.py)
READY_TIMEOUT_S = 180.0  # the world's start, with the camera's: the visual model's load and the renderer's start
RESULT_LOOK_S = 2.0  # how often `result`, waiting, asks whether the world still runs
START_LOOK_S = 0.5  # and how often `_wait_ready` does
# The real-time host's (the module's text):
REALTIME_ENDPOINT = "ipc:///run/rtb-world/bridge"  # the real-time host's world's bridge, in its own container alone
# The test bed's (the module's text): the folder of the bridge's volume where a login's keys wait for the tool
LOGIN_KEYS = "login"
REALTIME_READY_S = 300.0  # the world's start and the robot's boot, under a builder's load
# how long the seal waits for the world to say a boot failed, when the robot's container was gone as the link was laid on it
# or its address was asked for: a boot that fails at once ends the robot's container (rtb/hosts/realtime/launcher.py)
BOOT_GONE_S = 15.0
REMOVE_S = 600.0  # for the keeper to remove the episode's things: its queue's wait among it
WORK_KEEP_S = 60.0  # for a box's `/work` to be read out of its container (`_keep_work`)
KEEPER_SAY_S = 30.0  # for anything else said to the keeper at the episode's end
BOX_PIDS = 2048  # a box's processes and threads, since Docker's default is none
LOGIN_WAIT_S = 60.0  # for the robot's login to leave the agent's key, in its boot
# The cut, once the world has marked it in the run's folder (/out): the agent's interface on the robot's network down
# (`CUT_IF`, its name, which the seal found by the address Docker gave it there), from the proxy's image (busybox's `ip`),
# and then the time on the machine's boot clock and how it went (`CutHow`): `down`; `gone`, an interface no longer there,
# since Docker takes it away with the agent's container when that stops (the watch stops it past its disk); or `failed`,
# one still there. The seal judges it (`_judge_cut`): the cutter only says what it found. It looks for the mark every
# CUT_LOOK_S; a delay past CUT_WAIT_S on that clock is void, as is a cut that failed, and a cutter the seal hasn't heard
# from CUT_GONE_S after the world's result.
CUT_IF = "RTB_CUT_IF"  # the world's mark is CUT, the cutter's CUT_DONE (rtb/hosts/realtime; a match side's: `cut_of`)


class CutHow(StrEnum):
    """How the cutter found the agent's interface on the robot's network (`CUTTER`'s word, `cut.json`'s `how`)."""

    DOWN = "down"
    GONE = "gone"
    FAILED = "failed"


NET_DEVICES = "/sys/class/net"  # a container's network interfaces, each with its hardware `address`
CUT_LOOK_S, CUT_WAIT_S, CUT_GONE_S = 0.05, 1.0, 5.0
SOLVER, TOOL = "solver", "tool"  # who plays a side, beside the house's levels (the module's text)
# /proc/uptime, the cutter's clock, gives hundredths of a second, cut down: the cut was at most this much after the time it
# says. `_cut_done` takes the latest it could have been, so a cut in the same hundredth as the world's mark is never early,
# and a delay is never judged shorter than it was (8 Nov: a cut 5 ms "before" the mark failed the cut test).
UPTIME_TICK_S = 0.01


def cutter_script(cut: str, done: str) -> str:
    """The cutter's program: it waits for the world's mark `cut` in /out, takes the interface down, and writes `done`. It
    stays up after, as the seal's own container on the agent's side, where the watch reads Docker's disk (`_disk_free`).
    A lone agent's waits for CUT; a match side's for its own side's (`cut_of`)."""
    return (f"until [ -e /out/{cut} ]; do sleep {CUT_LOOK_S:g}; done; "
            f"if ip link set \"${CUT_IF}\" down; then how=down; elif [ ! -e \"{NET_DEVICES}/${CUT_IF}\" ]; then how=gone; "
            f"else how=failed; fi; echo \"$(cut -d' ' -f1 /proc/uptime) $how\" > /out/{done}; exec sleep 2147483647")


# A lockstep world's first request, from inside its own container (`start_clock`): only RTB's programs ever run there
HELLO = ("from rtb.core.bridge_client import BridgeClient; "
         f"BridgeClient('{BRIDGE_ENDPOINT}', timeout_ms=20000).ask('hello')")
WORLD_PYTHON = "/rtb/.venv/bin/python"  # the world image's
WORLD_MAIN = ["-m", "rtb.trial"]  # the world's program (rtb/trial/world.py), after WORLD_PYTHON


def gpu_ready() -> bool:
    """The world's image (built) draws on a GPU of this machine's, given it as a renderer's container is
    (rtb/render/start.py, rtb/hosts/gpus.py's `container_args`): a context opened there as a renderer opens one comes
    up on the GPU. False where the cameras here draw on the CPU, which needs no GPU, and where the GPU can't be reached
    from a container."""
    from ..hosts import gpus

    may = gpus.candidates()
    if not may:
        return False
    run = subprocess.run(["docker", "run", "--rm", "--pull", "never",
                          *gpus.container_args(may[0], docker_cli.docker_on_wsl2()), "--entrypoint", WORLD_PYTHON,
                          IMAGES["world"], "-c",
                          "import json; from rtb.render.gl import drawn_by; print(json.dumps(drawn_by()))"],
                         capture_output=True, text=True)
    return run.returncode == 0 and '"gl"' in run.stdout


def build(*names: str, once: str | None = None, robot: str | None = None) -> None:
    """Make sure this tree's images are on this machine: the seal's three, or those `names` names, and a robot
    computer's image (ROBOT_IMAGES) when `names` names it or when `robot`'s kit declares one (`kits.wire.realtime`: a
    robot on the real-time host, the TurtleBot3 Burger's in every paid run of it), since `docker run --pull never`
    would otherwise fail for want of it.

    It builds nothing that is there (rtb/install/images.py's `ensure`, which says how an image is made): an image's
    name carries the fingerprint of the tree it holds, so one `docker image inspect` of the names says whether this
    tree's are there, and a run's trials after the first pay that and no build (until 29 November 2026 each
    ran three builds). Processes that ask at once (the seal's test lanes, a run's trials) take turns at what is
    missing, and the ones that waited find it made. With no arguments it leaves a checkout ready to run a sealed
    episode of a robot with no computer of its own, as it always did; a deploy names all seven
    (`build(*IMAGES, *ROBOT_IMAGES)`).

    `once` (a test run's id) did what the names now do, kept one run's workers from building the same image again, and
    is ignored: its callers still pass it."""
    from ..kits.wire import realtime

    declared = realtime(robot) if robot else None
    _images.ensure(*(names or (*IMAGES, *([declared.image] if declared else []))))


def is_place_world(case_or_path) -> bool:
    """Return True when the case uses a zero-Blender `Place` world (`place:` in YAML, no Blender `layout:`)."""
    from ..core.case import Case, load_case
    from ..core.world import WorldMap, uses_place

    case = case_or_path if isinstance(case_or_path, Case) else load_case(case_or_path)
    return uses_place(WorldMap.load(case.world))


def prepare_camera(case_path: str | Path, seed: int) -> None:
    """Build on the host what a world container's cameras read from the render cache (`build_visuals`)."""
    from ..blender.visual import build_visuals
    from ..core.case import load_case

    case = load_case(case_path)
    if is_place_world(case):
        return  # Place worlds stream cameras directly in GPU MuJoCo (place_camera.py), zero Blender needed
    build_visuals(case, seed)


def shaping(link, stream, dev: str = "eth0") -> list[list[str]]:
    """The `tc` commands (arguments after `tc`) that lay two links on a container's interface `dev`: a two-band `prio`
    root whose every packet goes to the first band, the robot's `link` (netem), but for TCP to or from the camera
    stream's port, which goes to the second, the stream's own (`kits.wire.CameraStream`)."""
    port = str(stream.port)
    return [["qdisc", "add", "dev", dev, "root", "handle", "1:", "prio", "bands", "2", "priomap", *["0"] * 16],
            ["qdisc", "add", "dev", dev, "parent", "1:1", "handle", "10:", "netem", *link.netem()],
            ["qdisc", "add", "dev", dev, "parent", "1:2", "handle", "20:", "netem", *stream.link.netem()],
            *[["filter", "add", "dev", dev, "parent", "1:", "protocol", "ip", "prio", "1", "u32",
               "match", "ip", "protocol", "6", "0xff", "match", "ip", way, port, "0xffff", "flowid", "1:2"]
              for way in ("sport", "dport")]]


class Unjudged(RuntimeError):
    """RTB's own judging of a run failed after its agent had run (its watch, its cutter's word, its compute's samples):
    neither the solver's doing nor a verdict. It carries what there was by then: the world's `result`, the `void` the
    watch had found, and the solver's failures it had scored (`scored`)."""

    def __init__(self, why: BaseException, result: dict, void: dict | None, scored: list[dict]):
        super().__init__(str(why) if isinstance(why, RuntimeError) else f"{type(why).__name__}: {why}")
        self.result, self.void, self.scored = result, void, scored

    def as_result(self) -> dict:
        """The result the run's record carries. A void found before the failure is its void. A solver's failure scored
        before it (a container stopped past its disk's cap) still counts, so no solver leaves a failure by way of RTB's.
        Any other run is void, `unjudged`: the machine's, and run again."""
        void = self.void or (None if self.scored else {"failure": "unjudged", "why": f"RTB's judging failed: {self}"})
        return {**self.result, "scored": self.scored, **({"void": void} if void else {})}


class NetworkUnavailable(MachineUnready):
    """The episode's network could not be made: the machine's networks, or its Docker's, and no solver's doing."""

    failure = "network_unavailable"


NO_HOST_ADDRESS = "com.docker.network.bridge.inhibit_ipv4=true"  # a network's containers have no address of the host's


def make_network(name: str, *options: str, labels: list[str] | tuple = ()) -> None:
    """Make one of RTB's networks, `--internal` and with no address for Docker's machine (with `options`), or fail by name
    (`NetworkUnavailable`): the one place
    RTB makes a Docker network. Its subnet is one of RTB's own range, named to Docker here (rtb/box/subnets.py, 29
    November 2026: a /28 of `RTB_NETWORKS`, by default 172.16.0.0/16, tried in turn past those the host routes and those
    Docker says it has), unless `options` name one (a test's stand-in internet). Before, Docker gave each a subnet from
    its address pools, which hold about 31 on this machine by default and are shared with every project's networks, so no batch could have had 40 episodes' networks at once.

    `labels` are its trial's (rtb/keeper/client.py's `TrialLine.labels`): a run cut short never removes its own
    network, and on 4 November 15 of them filled Docker's pools and made a paid batch's sealed episodes invalid. The
    machine's keeper removes a trial's things by those labels, the networks last, when its owner is gone; until
    1 December 2026 each new network first pruned RTB's networks with no container and of some age. A subnet is its
    network's and no one else's record: it is free again once the network is gone."""
    own = any(option == "--subnet" or option.startswith("--subnet=") for option in options)
    why, tried, transient = "", 0, 0
    for subnet in [None] if own else subnets.candidates(name):
        for _ in range(3):
            try:
                docker_cli.docker("network", "create", "--internal", "-o", NO_HOST_ADDRESS, "--label", f"{LABEL}={name}",
                                  *labels, *([] if subnet is None else ["--subnet", str(subnet)]), *options, name)
                return
            except subprocess.CalledProcessError as failed:
                why = ((failed.stdout or "") + (failed.stderr or "")).strip()
            if docker_cli.is_transient_docker_error(why) and transient < 3:
                transient += 1
                time.sleep(0.2 * transient)
                continue
            break
        tried += 1
        if subnet is None or not subnets.taken(why):  # any refusal but "another network has this subnet": not tried again
            break
    else:
        held = f"Docker has a network on each of the {tried} tried" if tried else "the host routes every one of them"
        raise NetworkUnavailable(f"the network {name} could not be made: RTB's range for its networks, "
                                 f"{subnets.rtb_range()}, had no free /{subnets.PREFIX} for it ({held}; `docker network "
                                 f"ls` and `ip route` list them): set RTB_NETWORKS to a private range this machine and "
                                 f"its Docker don't use. {why}".strip())
    if "address pool" in why or "non-overlapping" in why:
        raise NetworkUnavailable(f"the network {name} could not be made: Docker's address pools are full (about 31 "
                                 f"networks by default, shared with every project; `docker "
                                 f"network ls` lists them): {why}")
    raise NetworkUnavailable(f"the network {name} could not be made: {why}")


def _reassembled(container: str) -> int | None:
    """How many IP fragments a running container's network stack has taken in (`/proc/net/snmp`'s ReasmReqds), or
    None if it cannot be read."""
    try:
        said = docker_cli.docker("exec", container, "cat", "/proc/net/snmp", check=False, timeout=STEP_S)
    except subprocess.TimeoutExpired:
        return None
    rows = [line.split() for line in said.splitlines() if line.startswith("Ip:")]
    if len(rows) < 2 or "ReasmReqds" not in rows[0]:
        return None
    return int(rows[1][rows[0].index("ReasmReqds")])


def _boot_time(path: Path) -> float | None:
    """A time on the machine's boot clock, as the world and the cutter write theirs, or None while there's none or it's
    half written."""
    try:
        return float(path.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None


def _cut_done(path: Path) -> tuple[float, CutHow] | None:
    """The cutter's word (`CUTTER`): when, on the machine's boot clock, at the end of the hundredth /proc/uptime gave
    (`UPTIME_TICK_S`), and how (`CutHow`); None while there's none or it's half written."""
    try:
        when, how = path.read_text(encoding="ascii").split()
        return float(when) + UPTIME_TICK_S, CutHow(how)
    except (OSError, ValueError):
        return None


# Built-in real-time kits whose sealed multi-robot matches are proven at Ladder Rung 4; any additional robot with a
# passing `ladder_rung4` gate in its `proof.json` is admitted automatically via `rung4_admitted_kits()`.
BOXED_REALTIME = frozenset({"lekiwi", "microduck"})


def rung4_admitted_kits(proofs_dir: Path | None = None) -> frozenset[str]:
    """Return every real-time kit admitted to boxed multi-robot matches: built-in `BOXED_REALTIME` plus any robot
    package carrying a passing `ladder_rung4` gate in `proof.json`."""
    admitted = set(BOXED_REALTIME)
    roots = [proofs_dir] if proofs_dir is not None else []
    cache_env = os.environ.get("RTB_CACHE")
    if cache_env:
        roots.append(Path(cache_env) / "proofs")
    robots_dir = Path(__file__).resolve().parents[1] / "robots"
    if robots_dir.is_dir():
        roots.append(robots_dir)
    for root in roots:
        if not root or not root.is_dir():
            continue
        for pfile in root.rglob("*proof.json"):
            try:
                data = json.loads(pfile.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            gates = data.get("gates") or {}
            rung4 = gates.get("ladder_rung4")
            if data.get("passed") and isinstance(rung4, dict) and rung4.get("passed") and data.get("robot"):
                admitted.add(str(data["robot"]))
    return frozenset(admitted)


def refusal(case, players: Mapping[str, str] | None = None, *, proofs_dir: Path | None = None) -> str | None:
    """Why a sealed trial cannot serve these players. Scripted robots belong to the world."""
    from ..core.categories import has_body
    from ..kits.wire import camera_stream, realtime, world_ros

    if case.roster is not None:
        roster = case.to_roster()
        if any(entry.role not in ("solver", "scripted") for entry in roster.entries):
            return "a boxed roster supports solver and scripted roles"
        if any(len(group) > 1 for group in roster.solver_groups().values()):
            return f"the {roster.topology} roster shares a solver between robots. Use per_robot for independent solvers."
    for spec in case.scripted:
        if not has_body(spec.name, case.engine):
            return f"scripted robot {spec.entity} has no {case.engine} body for {spec.name}"
    if why := _path_conflict(case):
        return why
    boxed = [r for r in case.robots if r.role == "solver" and (players or {}).get(r.entity, SOLVER) == SOLVER]
    # The joint-boot proof applies to computers sharing the host pacer. A native
    # wire in the world has no computer to boot.
    computers = [r.name for r in case.robots if realtime(r.name) is not None]
    if boxed and len(computers) > 1:
        admitted = rung4_admitted_kits(proofs_dir)
        if missing := sorted(set(computers) - admitted):
            return (f"a match of {' and '.join(missing)} with a solver in a box is not shown on the real-time host: only "
                    f"{' and '.join(sorted(admitted))}'s are (BOXED_REALTIME)")
    if case.match is None:
        if sum(world_ros(r.name) for r in boxed) > 1:
            return "a boxed roster can host only one imported ROS 2 interface"
        return None
    if computers:
        return None
    streams = {view.side: camera_stream(case.kit, view.robot.options) is not None for view in case.sides()}
    if len(set(streams.values())) > 1:
        return (f"a camera stream on side {next(s for s, on in streams.items() if on)} alone: the trial lays one link "
                "on every interface, so both sides turn it on or neither")
    return None


def world_rules(interfaces: dict[str, str], addresses: dict[str, str], ros: str | None = None) -> list[list[str]]:
    """The `iptables` rules (arguments after `iptables`) of a world's namespace that is on several sides' networks:
    on each side's interface, drop what is not for the world's own address there; and forward nothing."""
    rules = []
    for side, dev in interfaces.items():
        if side == ros:
            # DDS domain 0 discovery on this robot's interface only.
            rules.append(["-A", "INPUT", "-i", dev, "-p", "udp", "-d", "239.255.0.1", "--dport", "7400", "-j", "ACCEPT"])
        elif ros is not None:
            for chain, direction, port in (("INPUT", "-i", "--dport"), ("OUTPUT", "-o", "--sport")):
                rules.append(["-A", chain, direction, dev, "-p", "udp", port, "7400:7649", "-j", "DROP"])
        rules.append(["-A", "INPUT", "-i", dev, "!", "-d", addresses[side], "-j", "DROP"])
    return [*rules, ["-P", "FORWARD", "DROP"]]


class Made(Enum):
    """What of Docker's a trial makes and its end removes (`Trial`'s text)."""

    CONTAINER = "container"
    BOX = "box"  # a solver's box
    PROXY = "proxy"  # a way out's proxy once it is up and fenced, a container a boot tried again keeps
    VOLUME = "volume"
    NETWORK = "network"
    STACK = "stack"  # the real-time host's `Stack`: the world's container, the robots' and their volumes


@dataclass(frozen=True)
class Down:
    """Nothing of the trial's world or robots known yet (`Trial`'s text)."""


@dataclass(frozen=True)
class Up:
    """A world that is on its sides' networks itself: its address on each, by side, once its container runs."""

    world_ips: Mapping[str, str]


@dataclass(frozen=True)
class Booting:
    """A real-time boot under way: its stack, made; its robots' addresses not yet asked of Docker."""

    stack: Stack


@dataclass(frozen=True)
class Booted:
    """A real-time boot set up: its stack, and each side's robot's address on its network, by side."""

    stack: Stack
    robot_ips: Mapping[str, str]


_UP_NEXT: dict[type, frozenset[type]] = {
    Down: frozenset({Up, Booting}),
    Up: frozenset(),
    Booting: frozenset({Booted, Booting}),  # a boot tried again, whether or not the failed one was set up
    Booted: frozenset({Booting}),
}


def _end(side: str) -> str:
    """What a side's things' names end with: nothing for a lone robot's, `-<side>` for a match's."""
    return "" if side == "robot" else f"-{side}"


def _path_conflict(case) -> str | None:
    """Prevent one participant's mounts or files from aliasing another's, including the lone-robot layout."""
    entities = {r.entity for r in case.robots}
    reserved = {record.WORLD, record.MACHINE, BOOTED, AGENT_SET, "boot-1"}
    if "robot" in entities:
        reserved.update((record.EYES, record.SOLVER))
    # Fresh stacks clear any cut left from a previous lone trial or a/b match too.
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
    """Forward the requested timing to the world, which resolves it against the selected robot."""
    args = []
    if limit_s is not None:
        args += ["--limit-s", str(limit_s)]
    if time_scale is not None:
        args += ["--time-scale", str(time_scale)]
    return args


class Trial:
    """One trial (the module's text): `with Trial(case, seed, out_dir, robot=...) as trial:` waits for room and brings
    up the world, the robots and, on the real-time host, the boxes; then `trial.box(side)` is a side's box (its
    container's name, started now where the boot did not), `trial.start_clock()` starts a clock that waits for a first
    word, `trial.run(command, side=...)` runs a command in a box and waits for it, and `trial.result()` is the world's
    result with the trial's verdict.

    `robot` is a lone case's robot (a match's two are its file's kit). `players` says who plays each side, by side
    (`robot`; a match's `a` and `b`): `SOLVER` (the default), the house's level, or `TOOL` (a lone real-time robot's
    test bed). `camera`: None, each side's camera as its case gives it over its own link; False, none drawn; a dict, a
    lone robot's camera option in the case's place (`{"hz": 30}`: a measurement's rate). `link`: the robot's radio is
    laid on each side's interfaces. `share` and `way_out` are every box's (a match's are twins); `images` each side's
    box's image, by side, or one for all (RTB's own where not given).

    On leaving, a world that has written its result is stopped (its linger, which answers a solver still at work,
    ends) and let close its camera's last frames before it is removed, and `world_exit` is its exit code (`rtb
    serve`'s: 0 if the task was done, else 1, or 2 if its own result is void or says its owner stopped it; None:
    killed or removed before it ended, or never run). `fragments` is how many IP fragments each box took in, by side
    (None: not read): the robots' own protocols send none, since every network's fragments wait in one pool of the
    Docker host's kernel.

    Its life is `life` (rtb/trial/life.py), which alone moves it; a public call out of its turn raises. What it has
    learned of the world and the robots is `up`: `Down` until a world on its sides' networks runs (`Up`, `world_ips`)
    or a real-time boot has made its stack (`Booting`, `stack`) and asked each robot's address (`Booted`,
    `robot_ips`); a boot tried again is `Booting` with its own stack. It is kept once learned, through the end, which
    stops the stack; each is read through a property that refuses it while `up` doesn't hold it.

    What it makes of Docker's (`Made`) is kept in the order made (`_made`) as Docker is asked for it, since a `docker
    run` that fails can leave its container made, until the keeper has removed it (`_remove_made`: a failed boot's);
    the end removes that and nothing else. The watch over the containers' disks, and its verdict, is a `Watch`, a new
    one for each boot."""

    def __init__(self, case_path: CaseArg | str | Path, seed: int, out_dir: Path, *, robot: str | None = None,
                 players: Mapping[str, str] | None = None, wire: bool | None = None, way_out: WayOut = WayOut(),
                 camera: bool | dict | None = None, link: bool = True,
                 first_request_timeout_s: float = FIRST_REQUEST_TIMEOUT_S, linger_s: float = LINGER_S,
                 limit_s: float | None = None,
                 time_scale: float | None = None, disk_cap: int = DISK_CAP, world_main: str | None = None,
                 share: Share = Share(), images: Mapping[str, str] | str | None = None,
                 logins: Mapping[str, Sequence[str]] | Sequence[str] = (),
                 mounts: Mapping[str, str | None] | str | None = None,
                 solver: str | None = None):
        from ..core.case import load_case
        from ..core.categories import has_camera
        from ..core.pairs import case_for
        from ..core.runner import HOUSE_LEVELS
        from ..kits.wire import camera_stream, has_wire
        from ..kits.wire import link as robot_link
        from ..kits.wire import realtime as robot_realtime

        named = CaseArg.of(case_path)  # a file's path or a chain's text (rtb/core/case_arg.py)
        self._case_arg = named
        self.case_path = named.source  # as `load_case` takes it here
        self.case = named.inside()  # as the world's image is given it (in-repo path, chain, or /rtb-content mount)
        loaded = load_case(self.case_path)
        self.match = loaded.match is not None
        self.multi = loaded.is_multi_robot
        if self.multi:
            if robot not in (None, loaded.kit):
                raise ValueError(f"{loaded.id} specifies its own robots: it takes no other robot ({robot})")
            self.robot, self.played = loaded.kit, loaded
        else:
            if robot is None:
                raise ValueError(f"{loaded.id} has one solver: its trial names its robot")
            self.robot, self.played = robot, case_for(loaded, robot)
        views = {view.robot.entity: view for view in self.played.sides()}
        self.sides = tuple(views)
        # who plays each side (the module's text)
        self.players = {side: (players or {}).get(side, SOLVER) for side in self.sides}
        if unknown := sorted(set(players or {}) - set(self.sides)) + sorted(
                {p for p in self.players.values() if p not in (SOLVER, TOOL) and p not in HOUSE_LEVELS}):
            raise ValueError(f"{loaded.id}: a side of {list(self.sides)} is played by a solver ({SOLVER!r}), by the "
                             f"house at a level ({sorted(HOUSE_LEVELS)}) or by a tool attached by hand ({TOOL!r}): "
                             f"no {unknown}")
        self.boxed = tuple(side for side in self.sides if self.players[side] == SOLVER)  # the sides with a box
        self.tooled = tuple(side for side in self.sides if self.players[side] == TOOL)  # a test bed's
        self.served = (*self.boxed, *self.tooled)  # the sides the world serves a task channel
        self.house = {side: level for side, level in self.players.items() if level not in (SOLVER, TOOL)}
        if (self.multi or self.played.scripted) and (why := refusal(self.played, self.players)):
            raise ValueError(f"{loaded.id}: {why}")
        self.computers = {r.entity: kit for r in self.played.robots if (kit := robot_realtime(r.name)) is not None}
        if self.tooled and (self.realtime is None or self.multi):
            raise ValueError(f"{self.robot}'s {loaded.id}: only a lone robot with its own container has a test bed")
        self.seed, self.out_dir = seed, Path(out_dir).resolve()
        self.wire = has_wire(self.robot) if wire is None else wire
        if self.multi and self.served and wire is None:
            available = {s: has_wire(views[s].robot.name) for s in self.served}
            if any(available.values()) and not all(available.values()):
                raise ValueError(f"{loaded.id}: missing native interfaces for {[s for s in self.served if not available[s]]}")
            self.wire = all(available.values())
        self.way_out = way_out  # how far each box reaches beyond its robot (rtb/box/network.py)
        self.share = share  # each box's share of the machine (rtb/box/share.py)
        self.solver = solver  # solver identity scoping keeper box CPU/memory measurements
        self.first_request_timeout_s, self.linger_s = first_request_timeout_s, linger_s
        self.limit_s = limit_s
        self.time_scale = time_scale
        self.disk_cap, self.world_main = disk_cap, world_main  # `disk_cap`: a robot's container's
        # the sides whose camera the world draws, and a lone robot's camera option in its case's place
        self.camera_option = camera if isinstance(camera, dict) and camera else None
        if camera is None:
            self.cameras = tuple(side for side in self.sides if has_camera(views[side], sealed=True))
        else:
            self.cameras = self.sides if camera else ()
        options = views[self.sides[0]].robot.options  # a match's two robots are one kit's: side a's
        self.options = options
        self.links = {s: robot_link(view.robot.name) if link else None for s, view in views.items()}
        self.link = self.links[self.sides[0]]
        # a camera stream the case turns on, beside the robot's link, has a link of its own (`_shape`)
        self.streams = {s: camera_stream(view.robot.name, view.robot.options) if link else None
                        for s, view in views.items()}
        self.camera_stream = self.streams[self.sides[0]]
        self.tag = tag = uuid.uuid4().hex[:8]  # its trial's id on the machine's keeper, and in its things' names
        self.world = f"rtb-world-{tag}"
        self.networks = {side: f"rtb-seal-{tag}{_end(side)}" for side in self.sides}
        self.boxes = {side: f"rtb-agent-{tag}{_end(side)}" for side in self.boxed}
        self.cutters = {side: f"rtb-cut-{tag}{_end(side)}" for side in self.boxed}
        self.world_nets = {s: net for s, net in self.networks.items() if s not in self.computers}
        self.proxies = {side: f"rtb-proxy-{tag}{_end(side)}" for side in self.served}
        self.box_volumes = {side: f"rtb-box-{tag}{_end(side)}" for side in self.served}
        own = IMAGES["agent"]
        self.images = {side: (images if isinstance(images, str) else (images or {}).get(side)) or own
                       for side in self.served}
        self.mounts = {side: (mounts if isinstance(mounts, str) else (mounts or {}).get(side))
                       for side in self.boxed}
        # each box's solver's logins (rtb/box/login.py), a lone trial's or by side, lent as its box starts
        # (`_start_box`)
        if isinstance(logins, Mapping) and (stray := sorted(set(logins) - set(self.boxed))):
            raise ValueError(f"{loaded.id}: logins for {stray}, which no solver of a box plays")
        if not isinstance(logins, Mapping) and logins and self.boxed != ("robot",):
            raise ValueError(f"{loaded.id}: a list of logins is a lone solver's box's; by side for {self.boxed}")
        self.logins = {side: list(logins.get(side, ()) if isinstance(logins, Mapping) else logins)
                       for side in self.boxed}
        self.lent: dict[str, login.Lent] = {}  # each box's logins, once lent: its solver's run gives them back
        self.given_back: dict[str, list[str]] = {}  # what each side's logins' last give-back said (`_give_back`)
        self.line: keeper.TrialLine | None = None  # its trial's line to the keeper, from `__enter__` to `__exit__`
        self.world_exit: int | None = None
        self.fragments: dict[str, int | None] = {side: None for side in self.sides}
        self.ended: Stopped | None = None  # how the world ended, once `result` has seen it stopped with none
        self._world_asked = 0.0  # when `over` last asked Docker about the world (`time.monotonic`)
        self.life = L.Life(self.out_dir, f"the trial of {loaded.id}")
        self.up: Down | Up | Booting | Booted = Down()  # what it has learned (the class's text)
        self._made: list[tuple[Made, str]] = []  # in the order made (the class's text)
        self._leaving = False
        self._watch = Watch(self._look_at_disks, self.out_dir)  # and its verdict: a failed boot's next has a new one

    @property
    def realtime(self):
        """A computer when the trial needs a paced stack. Use computers[side] for per-robot decisions."""
        return next(iter(self.computers.values()), None)

    def folder(self, side: str) -> Path:
        """A side's own part of the trial's folder (rtb/record's `side`): a lone robot's is the folder itself, a match
        side's its side's."""
        return record.side(self.out_dir, side)

    def world_endpoint(self, side: str) -> str:
        """A side's endpoint on the bridge, the world's own (the constants' text): a socket in its container on the
        real-time host, else a port of its loopback."""
        if self.realtime is not None:
            return f"{REALTIME_ENDPOINT}{_end(side)}"
        return f"tcp://127.0.0.1:{BRIDGE_PORT + self.sides.index(side)}"

    def world_tasks(self, side: str) -> str:
        """A side's task channel's socket as the world has it: on that side's box's volume."""
        return f"{WORLD_BOX}{_end(side)}/{TASKS}"

    def serve_argv(self) -> list[str]:
        """The world container's command line, after `python -m rtb.trial`: the case as the image is given it
        (`CaseArg.inside`), then the trial's own: each served side's endpoint, task channel and wire, each of the
        house's sides, its seed and its limits. A match's are each named by side (`a=...`). On the real-time host a
        wire binds nothing (the robot's container serves its interface) and marks its side's cut; elsewhere a lone
        world binds its wire on its one network, and a match's on each side's, at its own address there."""
        def of(side: str, value: str) -> str:
            return f"{side}={value}" if self.multi else value

        served = [arg for side in self.served for arg in ("--endpoint", of(side, self.world_endpoint(side)),
                                                         "--tasks", of(side, self.world_tasks(side)))]
        wires = []
        for side in self.served if self.wire else ():
            host = f"@{self._subnets[side]}" if self.multi and side in self.world_nets else "0.0.0.0"
            wires.extend(("--wire", of(side, host)))
        house = [arg for side, level in self.house.items() for arg in ("--house", of(side, level))]
        clock = [] if self.realtime is not None else ["--first-request-timeout", str(self.first_request_timeout_s)]
        limit = timing_args(self.limit_s, self.time_scale)
        return [self.case, *([] if self.multi else ["--robot", self._robot_inside()]), "--seed", str(self.seed),
                *served, *wires, *house, "--sealed", "--run-dir", "/out", *clock, "--linger", str(self.linger_s),
                *self._camera_option(), *limit]

    def _robot_inside(self) -> str:
        """Container-side robot reference: in-repo name, or `/rtb-content/...` mount path for external robot packages."""
        import hashlib

        from ..core.case_arg import CONTENT_MOUNT
        from ..core.world import REPO

        p = Path(self.robot)
        if not p.exists():
            return self.robot
        rp = p.resolve()
        # Check if already mounted as a sibling dep of an external case
        if self._case_arg.mount() is not None:
            for dep_host, dep_rel in self._case_arg.relative_deps():
                if dep_host.resolve() == rp:
                    return f"{CONTENT_MOUNT}/{self._case_arg.digest()}/{dep_rel}"
        if rp.is_relative_to(REPO):
            rel = rp.relative_to(REPO)
            if not any(rel.parts[:len(pre)] == pre for pre in (("runs",), ("batches",), ("assets",), ("cases", "custom"))):
                return rel.as_posix()
        digest = hashlib.sha256(str(rp).encode("utf-8")).hexdigest()[:12]
        return f"{CONTENT_MOUNT}/robot-{digest}"

    def _require(self, called: str) -> None:
        """A public call made while the trial is open (`life.OPEN`), or refused by name."""
        self.life.require(called, *L.OPEN)

    def _up_to(self, up: Down | Up | Booting | Booted) -> None:
        """The one move of what it has learned (the class's text), by `_UP_NEXT`."""
        if type(up) not in _UP_NEXT[type(self.up)]:
            raise no_move(f"{type(self).__name__} of {self.out_dir}", self.up, up)
        self.up = up

    def _held(self, called: str, *kinds: type):
        """`up`, when it is one of `kinds`, or `called` refused by name."""
        if not isinstance(self.up, kinds):
            raise refused(type(self).__name__, called, self.up)
        return self.up

    @property
    def world_ips(self) -> dict[str, str]:
        """The world's address on each side's network, by side, once it has them (`Up`)."""
        return dict(self._held("world_ips", Up).world_ips)

    @property
    def world_ip(self) -> str:
        """A lone world's address on its network."""
        return self.world_ips["robot"]

    @property
    def stack(self) -> Stack:
        """The real-time host's stack of the boot under way, or of the last one."""
        return self._held("stack", Booting, Booted).stack

    @property
    def robot_ips(self) -> dict[str, str]:
        """Each side's robot's address on its network, by side, once its boot's setup has asked Docker for it."""
        return dict(self._held("robot_ips", Booted).robot_ips)

    @property
    def robot_ip(self) -> str:
        """A lone robot's address on its network."""
        return self.robot_ips["robot"]

    def robot_host(self, side: str) -> str:
        """Where a side's box finds its robot (`ROBOT_HOST`): the robot's own container's address, or its world's."""
        return self.robot_ips[side] if self.realtime is not None else self.world_ips[side]

    def _making(self, kind: Made, name: str) -> str:
        """`name`, kept as made (the class's text)."""
        self._made.append((kind, name))
        return name

    def _made_of(self, *kinds: Made, since: int = 0) -> list[str]:
        """What of `kinds` the trial made, in the order made, from its `since`th thing on."""
        return [name for made, name in self._made[since:] if made in kinds]

    def _remove_made(self, things: list[tuple[Made, str]]) -> None:
        """Things the trial made, removed by the keeper, and kept as made unless it removed them (the class's
        text): a refused removal leaves them for the trial's end, and is said."""
        if not things:
            return
        try:
            _, left = self.line.remove([name for _, name in things], timeout_s=REMOVE_S)
        except RuntimeError as why:
            left = [str(why)]
        if left:
            report = f"the keeper could not remove {', '.join(name for _, name in things)}: {'; '.join(left)}\n"
            record.machine(self.out_dir).mkdir(parents=True, exist_ok=True)
            with open(record.machine(self.out_dir) / "teardown.log", "a", encoding="utf-8") as f:
                f.write(report)
            say(report)
            return
        for thing in things:
            self._made.remove(thing)

    @property
    def proxied(self) -> bool:
        """Every served side's way out is up and fenced (`Made.PROXY`): a boot tried again keeps them."""
        return bool(self.served) and all((Made.PROXY, self.proxies[side]) in self._made for side in self.served)

    @property
    def agents(self) -> list[str]:
        """The boxes made and not yet removed, in the order made, which the watch follows."""
        return self._made_of(Made.BOX)

    def _side_of(self, box: str) -> str:
        return next(side for side, name in self.boxes.items() if name == box)

    # ------------------------------------------------------------------------------------------------ the start
    def __enter__(self) -> Trial:
        self.life.require("__enter__", L.Made)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        clear(self.out_dir)  # another world's words, which would say this one is ready, or how it ended
        record.prepare(self.out_dir, self.sides)  # before any of its containers, which run as root
        try:
            if self.cameras:  # what the cameras read, built before the trial asks for its room
                prepare_camera(self.case_path, self.seed)
            self.line = keeper.TrialLine(self.tag, self.ask())  # waits for room: nothing is made before it
            self.life.to(L.Admitted(), keeper=self.line.keeper, trial=self.tag, kind=self.line.ask.kind)
            if self.realtime is not None:
                self._enter_realtime()
            else:
                self._enter_stepped()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _networks(self) -> None:
        for net in self.networks.values():
            if (Made.NETWORK, net) in self._made:
                self._remove_made([(Made.NETWORK, net)])
            make_network(self._making(Made.NETWORK, net), labels=self.line.labels(OTHER))
        self._subnets = {s: docker_cli.docker("network", "inspect", "-f", "{{(index .IPAM.Config 0).Subnet}}", net)
                         for s, net in self.world_nets.items()}

    def _world_network_args(self) -> list[str]:
        args = [arg for net in self.world_nets.values() for arg in ("--network", net)]
        if self.multi and args:
            args.extend(("--sysctl", "net.ipv4.ip_forward=0"))
        return args or ["--network", "none"]

    def _connect_world(self) -> dict[str, str]:
        """Fence the world's interfaces before any client can reach them."""
        if not self.world_nets:
            return {}
        ips = {side: docker_cli.docker("inspect", "-f",
                                      f'{{{{(index .NetworkSettings.Networks "{net}").IPAddress}}}}', self.world)
               for side, net in self.world_nets.items()}
        if self.multi:
            interfaces = {side: self._robots_side(self.world, net) for side, net in self.world_nets.items()}
            from ..kits.wire import world_ros

            ros = next((r.entity for r in self.played.robots if r.entity in self.served and world_ros(r.name)), None)
            script = " && ".join(shlex.join(["iptables", *rule]) for rule in world_rules(interfaces, ips, ros))
            docker_cli.docker("run", "--rm", *self._aside(), "--network", f"container:{self.world}",
                              "--cap-add", "NET_ADMIN", "--entrypoint", "sh", IMAGES["proxy"], "-c", script)
            for side, dev in interfaces.items():
                self._shape(self.world, dev, side=side)
        else:
            self._shape(self.world)
        return ips

    def _enter_stepped(self) -> None:
        """A trial whose robots are stepped in their world (the module's text): its networks, the world on each of
        them, the radio on its interfaces, and its ready line, where it is `Held` until `start_clock`. A world every
        side of which the house plays starts its own clock there."""
        from ..kits import sheet_for

        self.life.to(L.Booting(1))
        self.line.boot()
        drawn = self._camera_args()  # its renderer first: a GPU with no room for one is the machine's, before
        # anything of the trial is made
        self._networks()
        self._make_box_volumes()
        self._sheet = sheet_for(self.robot, self.options)
        docker_cli.run_container(self._making(Made.CONTAINER, self.world), *self.line.labels(WORLD),
                                 *self.line.cpus(WORLD),
                                 *self._world_network_args(), *self._box_mounts(),
                                 *self._case_mounts(), *self._menagerie_mounts(), "-v", f"{self.out_dir}:/out", *drawn, "--entrypoint",
                                 WORLD_PYTHON, IMAGES["world"], *WORLD_MAIN, *self.serve_argv())
        self._up_to(Up(self._connect_world()))
        self._wait_ready()
        self.line.up()
        self._check_bound()
        if self.way_out.proxied:
            for side in self.served:
                self._start_proxy(side)
        self._watch.start()
        self.life.to(L.Held())
        if not self.served:  # the house alone: the world's clock waited for no one
            self.life.to(L.Running(1))

    def ask(self) -> keeper.Ask:
        """What the trial asks of the keeper (rtb/hosts/realtime/asks.py): its robots against its world, a camera for
        each side that has one, and a box for each side a solver or a tool plays, with its `share`."""
        if self.played.roster is not None or self.played.scripted:
            return ask_roster(self.played, boxes=dict.fromkeys(self.served, self.share),
                              cameras=self.cameras, option=self.camera_option,
                              solver=self.solver if self.served else None)
        return ask_of(self.realtime, self.realtime.image if self.realtime is not None else self.robot,
                      world=self.played.sides()[0].world, robots=len(self.sides), renderers=self.renderers,
                      cameras=self._camera_ask() if self.renderers else None,
                      boxes=(self.share,) * len(self.served),
                      solver=self.solver if self.served else None)

    @property
    def renderers(self) -> int:
        """The cameras the world draws with its device's renderer (rtb/render/): one for each side's."""
        return len(self.cameras)

    def _camera_ask(self) -> CameraAsk | None:
        """What a renderer of the world's draws and at what rate (asks.py's `CameraAsk`), which is part of what its
        trial's kind is: the kit's cameras, at the rate the case (or the trial's option in its place) serves."""
        return CameraAsk.of(self.played, self.camera_option)

    def _camera_option(self) -> list[str]:
        """`python -m rtb.trial`'s robot option for the cameras: the case's own, off, or a lone robot's option in the case's
        place. Off for a kit with cameras none of which is drawn."""
        if self.camera_option is not None:
            return ["--robot-opt", f"camera={json.dumps(self.camera_option)}"]
        if self.cameras:
            return []
        if self.match and self.realtime is None:  # a legacy kit with no camera takes no such option
            return ["--robot-opt", "camera=false"] if self._sheet is not None and self._sheet.cameras else []
        return ["--robot-opt", "camera=false"]

    def _camera_args(self) -> list[str]:
        """The world's container's word of the renderer its cameras draw with: that of the device its keeper gave it,
        started where none runs (rtb/render/start.py)."""
        from ..render.start import place_world_args, world_args

        if not self.renderers:
            return []
        dev = self.line.device or gpus.chosen()
        return place_world_args(dev) if is_place_world(self.played) else world_args(dev)

    def _start_proxy(self, side: str) -> None:
        """A side's way out (rtb/box/network.py): its proxy on Docker's default network (its way out), then on that
        side's, as `proxy`, and its fence. With the internet it runs the image's own configuration, which forwards to
        any address the fence lets it reach; with none, one written here for the addresses the run names alone. It
        has this machine's name where the run reaches it."""
        proxy, network = self.proxies[side], self.networks[side]
        if self.way_out.anti_collusion:
            files = anti_collusion_files(self.way_out.reach, self.way_out.allow_hosts)
            written = " && ".join(f"printf %s {shlex.quote(text)} > {path}" for path, text in files.items())
            started = ["--entrypoint", "sh", IMAGES["proxy"], "-c", f"{written} && exec tinyproxy -d -c {REACH_CONFIG}"]
        elif self.way_out.internet:
            started = [IMAGES["proxy"], HOME_CONFIG]
        else:
            written = " && ".join(f"printf %s {shlex.quote(text)} > {path}"
                                  for path, text in reach_files(self.way_out.reach).items())
            started = ["--entrypoint", "sh", IMAGES["proxy"], "-c", f"{written} && exec tinyproxy -d -c {REACH_CONFIG}"]
        docker_cli.docker("run", "-d", "--name", self._making(Made.CONTAINER, proxy), *self.line.labels(OTHER),
                          *self.line.cpus(OTHER), "--sysctl", "net.ipv6.conf.all.disable_ipv6=1",
                          "--sysctl", "net.ipv4.ip_forward=0",  # on two networks, it routes nothing between them
                          *(["--add-host", f"{HOST_NAME}:host-gateway"] if self.way_out.to_host else []), *started)
        docker_cli.docker("network", "connect", "--alias", "proxy", network, proxy)
        self._fence(proxy)
        # only now: a boot tried again must not keep a proxy that was never fenced
        self._made[self._made.index((Made.CONTAINER, proxy))] = (Made.PROXY, proxy)

    def _wait_ready(self, timeout_s: float = READY_TIMEOUT_S) -> None:
        """Until the world is ready: its `READY` in the trial's `world/`, looked for every CUT_LOOK_S, since the
        solver's clock starts then on the real-time host. Docker is asked every START_LOOK_S whether it still runs,
        and a world that has stopped raises why (`Stopped.start_error`; a real-time robot's `BootFailed` is tried
        again: `_enter_realtime`). One that isn't ready in time is the machine's fault only on Docker's word that
        memory ran out."""
        deadline, ask_docker = time.monotonic() + timeout_s, 0.0
        while time.monotonic() < deadline:
            if (record.world(self.out_dir) / READY).exists():
                return
            if time.monotonic() >= ask_docker:
                ask_docker = time.monotonic() + START_LOOK_S
                if isinstance(seen := self._look_at_world(), Stopped):
                    raise seen.start_error(docker_cli.logs(self.world))
            time.sleep(CUT_LOOK_S)
        match self._look_at_world():
            case Stopped() as stopped:
                raise stopped.start_error(docker_cli.logs(self.world))
            case ending.Running(oom_killed=True):
                raise WorldKilled(killed_why(f"it was ready, which it wasn't in {timeout_s:g} s"))
        raise TimeoutError(f"the world was not ready in {timeout_s:g} s")

    def _look_at_world(self) -> ending.Running | Stopped | None:
        """The world as Docker says it is (`state`); one that has stopped, with what it told (rtb/core/ending.py),
        which is read only then. None when Docker says nothing definite."""
        if (seen := docker_cli.state(self.world)) is None:
            return None
        running, exit_code, oom_killed = seen
        return ending.Running(oom_killed) if running else Stopped.of(self.out_dir, exit_code, oom_killed)

    def _enter_realtime(self) -> None:
        """The real-time host's trial (the module's text): the boxes' volumes, the networks, each robot's container
        and the world's (`Stack`, on the trial's line), told to hold its ready line (`HOLD`), the trial's setup in the
        robots' boot (`_set_up_realtime`), and the world's ready line, where the clock starts. A boot that fails,
        before any solver has seen a robot (`BootFailed`), is tried once more with new containers, the boxes among
        them, and the first try's files are kept in the trial's folder, in `boot-1`. One that fails at once can end a
        robot's container while the trial sets up beside it (`BOOT_GONE_S`): the same failed boot."""
        from ..hosts.realtime import BootFailed
        from ..hosts.realtime.boots import boot_tries
        from .stack import Stack

        self._camera_args()  # its renderer first, started where none runs: a GPU with no room for one is the
        # machine's, before anything of the trial is made (its stack's world is then told of it: stack.py)
        self._make_box_volumes()
        began = 0  # where in `_made` the boot under way began

        def boot(n: int) -> None:
            nonlocal began
            began = len(self._made)
            self.life.to(L.Booting(n))
            # Scripted peers have a real device volume and computer, but no solver or network.
            networks = {entity: self.networks.get(entity, "none") for entity in self.computers}
            stack = Stack(self.computers, self.out_dir, [self.world_main] if self.world_main else WORLD_MAIN,
                          renderers=self.renderers, line=self.line,
                          place_gpu=bool(self.renderers and is_place_world(self.played)),
                          network=networks, world_network_args=self._world_network_args(),
                          world_args=[*self._box_mounts(), *self._case_mounts(), *self._menagerie_mounts(), "-e", f"{HOLD}=1"])
            self._up_to(Booting(stack))
            self.world = self._making(Made.STACK, stack.world_name)
            # A boot tried again gets new networks, as it gets new containers, unless a way out's proxy holds these.
            stack.admit()
            if not self.proxied:
                self._networks()
            stack.world_argv = [*stack.world_argv, *self.serve_argv()]
            stack.start()
            try:
                self._set_up_realtime()
            except (subprocess.CalledProcessError, RuntimeError) as failed:
                try:
                    self._wait_ready(BOOT_GONE_S)  # `BootFailed`, if that's why: tried again
                except TimeoutError:
                    pass
                if isinstance(failed, MachineUnready):  # the machine's, and a void by its type: never a plain error
                    raise
                said = failed.stderr if isinstance(failed, subprocess.CalledProcessError) else ""
                raise RuntimeError(f"the trial's setup in the robot's boot failed: {failed} {said}") from failed
            self._wait_ready(REALTIME_READY_S)

        def tear_down(failed: BootFailed) -> None:
            """The failed boot's stack and the containers it made, but a proxy up and fenced, which the next keeps."""
            self._stop_watching()  # before its containers go: the next boot's setup starts a watch of its own
            self.stack.stop()
            self._made.remove((Made.STACK, self.stack.world_name))
            self._remove_made([(kind, name) for kind, name in self._made[began:] if kind in (Made.CONTAINER, Made.BOX)])

        boot_tries(self.out_dir, boot, tear_down)
        self._check_bound()
        self.life.to(L.Running(1))  # the world's ready line: the clock runs for every side
        self.line.up()  # and its world goes to the worlds' cores (rtb/keeper/keeper.py)

    def _box_volumes(self) -> dict[str, str]:
        """Each served side's box's volume, by where the world mounts it."""
        return {f"{WORLD_BOX}{_end(side)}": self.box_volumes[side] for side in self.served}

    def _make_box_volumes(self) -> None:
        """The boxes' volumes (`_box_volumes`), in memory: what a box and its world share, a socket and a login's
        keys."""
        for volume in self._box_volumes().values():
            docker_cli.docker("volume", "create", "--driver", "local", "--opt", "type=tmpfs", "--opt", "device=tmpfs",
                              "--opt", "o=size=16m,mode=0755", "--label", f"{LABEL}={volume}", *self.line.labels(OTHER),
                              self._making(Made.VOLUME, volume))

    def _box_mounts(self) -> list[str]:
        """The world's mounts of the boxes' volumes."""
        return [arg for target, volume in self._box_volumes().items()
                for arg in ("--mount", f"type=volume,source={volume},target={target}")]

    def _case_mounts(self) -> list[str]:
        """Read-only bind mounts for an external case/package (and optional external robot package) under `/rtb-content/`."""
        mounts = list(self._case_arg.docker_mount())
        p = Path(self.robot)
        if p.exists():
            inside = self._robot_inside()
            if inside.startswith("/rtb-content/robot-"):
                mounts.extend(["-v", f"{p.resolve()}:{inside}:ro"])
        return mounts

    def _menagerie_mounts(self) -> list[str]:
        """Read-only bind mount for the host's prefetched MuJoCo Menagerie cache (`/rtb-menagerie`) when present
        so suite-imported Menagerie robots run air-gapped inside the world container with zero base-image rebuilds."""
        from ..core.root import REPO

        mcache = (REPO / "assets" / "cache" / "menagerie").resolve()
        return ["-v", f"{mcache}:/rtb-menagerie:ro"] if mcache.is_dir() else []

    def _set_up_realtime(self) -> None:
        """The trial's part of a real-time start, all of it in the robots' boot, while the world holds its ready line
        (the module's text): for each side, the radio on its robot's interface and the robot's address on its
        network; for each side a solver or a tool plays, its way out, once; for each side a solver plays, its box on
        that network alone with the radio on it, the cutter in its network namespace waiting for its own side's cut,
        and a login robot's key; for a tool's, the key on the box's volume, where its container finds it; then the
        watch over the robots' and the boxes' containers, and the one `AGENT_SET`, which lets the world go on."""
        robot_ips = self._connect_world()
        for side in self.sides:
            if side not in self.computers:
                continue
            robot, net = self.stack.robot_names[side], self.networks[side]
            self._shape(robot, side=side)
            robot_ips[side] = docker_cli.docker("inspect", "-f",
                                                f'{{{{(index .NetworkSettings.Networks "{net}").IPAddress}}}}', robot)
            if not robot_ips[side]:
                raise RuntimeError(f"the robot's container {robot} has no address on its network {net}")
        self._up_to(Booted(self.stack, robot_ips))
        for side in self.served:
            if self.way_out.proxied and (Made.PROXY, self.proxies[side]) not in self._made:
                self._start_proxy(side)  # a boot tried again keeps the first's
        for side in self.boxed:
            self._start_box(side)
        self._watch.start()  # it follows `self.stack` and `self.agents`
        for side in self.boxed:
            if side in self.computers and self.computers[side].login:
                self._give_login(side, self.boxes[side])
        for side in self.tooled:  # on the box's volume, where the tool's container finds them (the image's entrypoint)
            if side in self.computers and self.computers[side].login:
                self._give_login(side, self.stack.world_name, f"{WORLD_BOX}{_end(side)}/{LOGIN_KEYS}", umask="022")
        (self.out_dir / AGENT_SET).write_text("", encoding="ascii")

    def _robots_side(self, container: str, network: str) -> str:
        """The container's interface on `network`: the one with the hardware address Docker gave it there. None, or
        more than one, raises: the cut must take down that one and no other."""
        mac = docker_cli.docker("inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{network}").MacAddress}}}}',
                                container)
        found = docker_cli.docker("exec", container, "sh", "-c", f"grep -lix {shlex.quote(mac)} {NET_DEVICES}/*/address",
                                  check=False) if mac else ""
        names = [path[len(NET_DEVICES) + 1:-len("/address")] for path in found.split()
                 if path.startswith(f"{NET_DEVICES}/") and path.endswith("/address")]
        if len(names) != 1 or len(found.split()) != 1:
            raise RuntimeError(f"{container} hasn't one interface with its address on {network} ({mac!r}): {found!r}")
        return names[0]

    def _stop_watching(self) -> None:
        """End a failed boot's watch, and give the next boot a new one, which carries on only its slowest look
        (`Watch`). Its `void.json`, if it found the boot void, goes with the boot's files (`keep_failed_boot`)."""
        self._watch.stop()
        self._watch = Watch(self._look_at_disks, self.out_dir, slowest=self._watch.slowest)

    def _look_at_disks(self, watch: Watch) -> None:
        """One look at what each box and any robot's container wrote of their own and at what's free on Docker's own
        disk, which the machine's keeper makes (rtb/keeper/disk.py), and `watch`'s verdict by it: a container past
        its cap (a box's `Share.disk_gb`, a robot's `disk_cap`) is stopped, and that's the solver's failure, scored
        (`disk_cap`, in `scored`): its own box's writes, or a login's on its robot. On a robot no solver logs in to,
        the robot's own programs wrote them: void, as the gate voids such a robot's symptoms (gate.py). So is one
        with more files of its own than Docker can count in a look's time, since nothing can then say it is under its
        cap. Docker's disk short (HOST_DISK_MIN_GB) while no container of the trial has passed its cap is the
        machine's: the solver's share wasn't there to use, so void (`host_disk_short`). No trial starts without room
        for every box's share (the keeper's rule: rtb/keeper/room.py), so a solver writing what it may can't bring
        that about. A look the keeper can't make raises, and the watch has failed."""
        watched = {**({name: "robot" for name in self.stack.robot_names.values()} if self.realtime is not None else {}),
                   **{name: "agent" for name in list(self.agents)}}
        # one stopped is done with, and walking its files again could only hang
        roles = {name: role for name, role in watched.items() if name not in watch.capped}
        caps = {name: (self.disk_cap if role == "robot" else self.share.disk_bytes) for name, role in roles.items()}
        looked = keeper.disk(self.line.trial, list(roles), caps=caps, exact=watch.want_exact)
        for name in looked["uncounted"]:
            if name in roles:
                why = (f"the {roles[name]}'s container had more files of its own than Docker could count in a look, "
                       "so its writes couldn't be held to its cap: stopped")
                if self._past_cap(watch, name, roles[name], {"why": why}):
                    return
        for name, size in looked["sizes"].items():  # a container gone has none
            cap = self.disk_cap if watched.get(name) == "robot" else self.share.disk_bytes
            if name in roles and name not in watch.capped and int(size) > cap:
                why = (f"the {roles[name]}'s container wrote {int(size) / 2**30:.2f} GiB of its own, past the "
                       f"{cap / 2**30:g} GiB it may: stopped")
                if self._past_cap(watch, name, roles[name], {"why": why, "bytes": int(size), "cap": cap}):
                    return
        free, drive = looked["free"], docker_cli.desktop_drive_free()  # on Windows, the drive Docker's disk grows on
        if free is None:
            raise RuntimeError("the keeper could not read what is free on Docker's disk")
        free = free if drive is None else min(free, drive)
        if free < HOST_DISK_MIN_GB * 2**30 and not watch.capped:
            for name in list(self.agents):  # the run is void: they'd only go on writing to a disk with none to spare
                docker_cli.docker("kill", name, check=False)
            watch.void_by({"failure": "host_disk_short", "bytes_free": free,
                           "why": f"Docker's disk had {free / 2**30:.2f} GiB free, under the {HOST_DISK_MIN_GB:g} GiB "
                                  f"it must keep, with no container of the episode past its cap: the machine's"})

    def _past_cap(self, watch: Watch, name: str, role: str, found: dict) -> bool:
        """Stop a container past its disk's cap: the solver's failure, in `scored`, or the trial's void on a robot no
        solver logs in to, which returns True."""
        docker_cli.docker("kill", name, check=False)
        voids = role == "robot" and not any(self.computers[s].login and self.stack.robot_names[s] == name
                                            for s in self.served if s in self.computers)
        watch.capped_by(name, {"failure": "disk_cap", "container": role, "name": name, **found}, voids=voids)
        return voids

    # ------------------------------------------------------------------------------------------------ the cuts
    def _judge_cuts(self) -> dict[str, float | None]:
        """Each solver's side's cut, judged on its own (`_judge_cut`): either's miss voids the trial."""
        return {side: self._judge_cut(side) for side in self.boxed if side in self.computers}

    def _judge_cut(self, side: str) -> float | None:
        """One side's cut's verdict, once the world's result is in: the world marked the cut before it, at that side's
        close or the limit (rtb/hosts/realtime/kit.py), so the cutter has had the whole hold window. Its delay, from
        the world's mark to the interface's going down (or the cutter's finding it gone with the box), both on the
        machine's boot clock, goes in `cut<-side>.json` with how it went; past CUT_WAIT_S, with no word from the cutter
        in CUT_GONE_S more, or with an interface still there that wouldn't go down, the trial is void: the robot may
        have reached the box after the cut. The delay, or None with no cut. A match's side cut at its close has the
        match's rest after it, and one cut at the match's end none, so no hold window."""
        whose = f"side {side}: " if self.multi else ""
        mark = _boot_time(self.out_dir / cut_of(side))
        if mark is None:
            if self.wire:
                raise RuntimeError(f"the world wrote its result with no cut marked in {self.out_dir / cut_of(side)}: "
                                   f"{whose}its wire was never cut")
            return None  # no wire: nothing to cut
        deadline = time.monotonic() + CUT_GONE_S
        while (done := _cut_done(self.out_dir / f"{CUT_DONE}{_end(side)}")) is None and time.monotonic() < deadline:
            time.sleep(CUT_LOOK_S)
        missed = {"failure": "cut_missed", "container": "cutter", "name": self.cutters[side]}
        if done is None:
            self._watch.void_by({**missed, "why": f"{whose}the cutter hadn't cut {CUT_GONE_S:g} s after the world's "
                                                  "result: the robot may have reached the box "
                                                  f"{'after its side was cut' if whose else 'through the hold window'}"})
            return None
        at, how = done
        delay = round(at - mark, 3)
        record.machine(self.out_dir).mkdir(parents=True, exist_ok=True)
        (record.machine(self.out_dir) / f"cut{_end(side)}.json").write_text(json.dumps({"delay_s": delay, "how": how}),
                                                                     encoding="utf-8")
        if how is CutHow.FAILED:
            self._watch.void_by({**missed, "why": f"{whose}the cutter couldn't take the box's interface on the robot's "
                                                  "network down, and it was still there: the robot may have reached "
                                                  "the box after the cut"})
        elif delay > CUT_WAIT_S:
            self._watch.void_by({**missed, "why": f"{whose}the cut took {delay:g} s from the world's mark, past the "
                                                  f"{CUT_WAIT_S:g} s it may: the robot may have reached the box in "
                                                  "that time"})
        return delay

    # ------------------------------------------------------------------------------------------------ the boxes
    def _box_args(self, side: str) -> list[str]:
        """What a side's box's container has, or a tool's (the module's text): its share (rtb/box/share.py), a limit
        on its processes, no log, its volume at BOX_RUN, and what says it is this trial's box (`_box_labels`)."""
        return [*self.share.docker_args(), "--pids-limit", str(BOX_PIDS), "--log-driver", "none",
                "--mount", f"type=volume,source={self.box_volumes[side]},target={BOX_RUN}"]

    def _start_box(self, side: str) -> None:
        """A side's box, running (rtb/box/solver.py's text): its container from its image on its side's network
        alone, idle until its solver's command is run in it, a match's with no capability; `rtb-task` in its path and
        `/work`; the robot's radio on its interface; on the real-time host, the cutter in its network namespace,
        waiting for its side's cut; and its solver's logins, lent before any clock starts (rtb/box/login.py), where a
        Docker that does not answer is the machine's (`NoAnswer`), so the trial is played again."""
        box = self.boxes[side]
        dev_mount = ["-v", f"{Path(self.mounts[side]).resolve()}:/opt/solver:ro"] if self.mounts.get(side) else []
        docker_cli.docker("run", "-d", "--name", self._making(Made.BOX, box), "--network", self.networks[side],
                          *self._box_args(side), *self._box_labels(side, sampled=True), *dev_mount,
                          "--cap-drop", "ALL", "--security-opt", "no-new-privileges", *self._env(side),
                          self.images[side], "sleep", "infinity")
        self._equip(box)
        self._shape(box, side=side)
        if side in self.computers:
            where = self._robots_side(box, self.networks[side])
            docker_cli.run_container(self._making(Made.CONTAINER, self.cutters[side]),
                                     "--label", f"{LABEL}={self.cutters[side]}", *self._aside(),
                                     "--network", f"container:{box}", "--cap-add", "NET_ADMIN",
                                     "-v", f"{self.out_dir}:/out", "-e", f"{CUT_IF}={where}", "--entrypoint", "sh",
                                     IMAGES["proxy"], "-c", cutter_script(cut_of(side), f"{CUT_DONE}{_end(side)}"))
        self.lent[side] = login.lend(self.logins[side], box)

    def _equip(self, box: str) -> None:
        """What RTB puts in a box whatever its image: the task channel's command, and `/work`, which whoever the
        image runs as may write in, as in /tmp (a match's box holds no capability, so nothing in it can be given to
        that user)."""
        import io
        import tarfile

        program = (Path(__file__).resolve().parents[1] / "box" / "rtb_task.py").read_bytes()
        packed = io.BytesIO()
        with tarfile.open(fileobj=packed, mode="w") as tar:
            entry = tarfile.TarInfo(Path(TASK_COMMAND).name)
            entry.size, entry.mode = len(program), 0o755
            tar.addfile(entry, io.BytesIO(program))
        subprocess.run(["docker", "cp", "-", f"{box}:{Path(TASK_COMMAND).parent.as_posix()}"], input=packed.getvalue(),
                       capture_output=True, check=True, timeout=STEP_S, **APART)
        docker_cli.docker("exec", "-u", "0", box, "sh", "-c", f"mkdir -p {WORK} && chmod 1777 {WORK}",
                          timeout=STEP_S)

    def _samples_under(self) -> str:
        """The name in the trial's folder of the keeper's under which it writes the samples of this boot's
        containers: the stack's id on the real-time host (rtb/trial/stack.py's `Stack.sample`), else the trial's own."""
        return self.stack.tag if self.realtime is not None else self.tag

    def _box_labels(self, side: str, sampled: bool = False) -> list[str]:
        """What says a container is a solver's box of this trial's: its labels and where it starts (rtb/keeper/
        client.py's `labels`, `cpus`). For the trial's own box (`sampled`), the labels also name the file its cgroup
        is sampled into each second by the keeper (`cgsample.AGENT_CPU` in its side's folder): its CPUs, its
        throttling, its memory and its waits, which `result` puts in the record beside the box's share (`compute`).
        Evidence, and never a void but for the kernel's kill of a container under its own limit (`memory_killed`).
        The file is there from now on, so the gate expects it."""
        if not sampled:
            return [*self.line.labels(BOX), *self.line.cpus(BOX)]
        place = (self.folder(side) / AGENT_CPU).relative_to(self.out_dir).as_posix()
        sample = f"{self._samples_under()}/{place}"
        (self.line.folder / sample).parent.mkdir(parents=True, exist_ok=True)
        (self.line.folder / sample).touch()
        return [*self.line.labels(BOX, sample), *self.line.cpus(BOX)]

    def _compute(self) -> tuple[dict, dict | None]:
        """The record's `compute` (rtb/hosts/realtime/gate.py's `compute`): each box's, each second from the world's
        ready line (`READY`'s time; before it, the first sample's), a match's by side; and the void, the kernel's kill
        in a box under its own limit (`memory_killed`)."""
        from ..hosts.realtime import gate

        self.line.keep(record.machine(self.out_dir), self._samples_under())  # the keeper's samples so far, machine/
        ready = record.world(self.out_dir) / READY
        zero_s = ready.stat().st_mtime if ready.exists() else None
        found = {side: gate.compute(record.side(record.machine(self.out_dir), side), zero_s) for side in self.boxed}
        void = next((void for _, void in found.values() if void is not None), None)
        blocks = {side: blocks for side, (blocks, _) in found.items()}
        return (blocks if self.multi else blocks.get("robot", {})), void

    def _give_login(self, side: str, to: str, directory: str = "~/.ssh", umask: str = "077") -> None:
        """A side's robot's login's key and the robot's own public key, in the container `to` (its box's ~/.ssh, as the
        robot's owner has them: `Realtime.login`; a test bed's, a folder of the box's volume, in the world's
        container). A robot's container that has gone (a boot that failed) raises at once."""
        robot, where = self.stack.robot_names[side], self.computers[side].login
        deadline = time.monotonic() + LOGIN_WAIT_S
        while (looked := subprocess.run(["docker", "exec", robot, "test", "-f", f"{where}/ready"], capture_output=True,
                                        text=True, encoding="utf-8", errors="replace", **APART)).returncode:
            if "is not running" in looked.stderr or "No such container" in looked.stderr:
                raise RuntimeError(f"the robot's container went before its login left the key: {looked.stderr.strip()}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"the robot's login left no key in {where} in {LOGIN_WAIT_S:g} s")
            time.sleep(0.5)
        key = docker_cli.docker("exec", robot, "cat", f"{where}/id_ed25519") + "\n"
        known = f"{self.robot_ips[side]} {docker_cli.docker('exec', robot, 'cat', f'{where}/host_key.pub')}\n"
        for file, text in (("id_ed25519", key), ("known_hosts", known)):  # bytes: a text pipe on Windows writes CRLF
            subprocess.run(["docker", "exec", "-i", to, "sh", "-c",
                            f"umask {umask} && mkdir -p {directory} && cat > {directory}/{file}"],
                           input=text.encode("ascii"), capture_output=True, check=True, **APART)

    def _env(self, side: str) -> list[str]:
        """A side's box's environment (the solver's contract): its robot's address, its task channel, its way out."""
        robot = self.robot_host(side)
        values = {"ROBOT_HOST": robot, TASKS_ENV: BOX_TASKS, **self.way_out.env(robot)}
        return [arg for k, v in values.items() for arg in ("-e", f"{k}={v}")]

    def _shape(self, container: str, dev: str = "eth0", *, side: str = "robot") -> None:
        """Lay the robot's link on a container's interface `dev` (netem), from a container that joins its network for
        the purpose: the container itself never holds the capability to change it. With a camera stream on, its
        port's traffic, either way, takes the stream's own link and the rest the robot's (`shaping`)."""
        link, stream = self.links[side], self.streams[side]
        if link is None:
            return
        if stream is None:
            docker_cli.docker("run", "--rm", *self._aside(), "--network", f"container:{container}",
                              "--cap-add", "NET_ADMIN", "--entrypoint", "tc", IMAGES["world"], "qdisc", "add", "dev", dev,
                              "root", "netem", *link.netem())
            return
        script = " && ".join(shlex.join(["tc", *args]) for args in shaping(link, stream, dev))
        docker_cli.docker("run", "--rm", *self._aside(), "--network", f"container:{container}", "--cap-add", "NET_ADMIN",
                          "--entrypoint", "sh", IMAGES["world"], "-c", script)

    def _aside(self) -> list[str]:
        """What a container the trial runs for a moment beside its own adds: the trial's labels and where it runs,
        so it is off the worlds' cores and goes with the trial should its owner's process die under it."""
        return [*self.line.labels(OTHER), *self.line.cpus(OTHER)]

    def _fence(self, proxy: str) -> None:
        """Refuse the proxy every private address but those the run names (rtb/box/network.py), from a container that
        joins its network namespace for the purpose: the proxy itself never holds the capability to change its
        rules."""
        upstreams = resolver_upstreams(docker_cli.docker("exec", proxy, "cat", "/etc/resolv.conf"))
        host = host_address(docker_cli.docker("exec", proxy, "cat", "/etc/hosts")) if self.way_out.to_host else None
        script = " && ".join(shlex.join(["iptables", *rule]) for rule in fence_rules(upstreams, self.way_out, host))
        docker_cli.docker("run", "--rm", *self._aside(), "--network", f"container:{proxy}", "--cap-add", "NET_ADMIN",
                          "--entrypoint", "sh", IMAGES["proxy"], "-c", script)

    def _check_bound(self) -> None:
        """The world's ready line names, for each side it serves, its endpoint on the bridge, the world's own, and
        its task channel on that side's volume; and a match's world on its sides' networks, each side's wire (each
        of the wire's addresses) at the address Docker gave the world on that side's network: else it bound another,
        and the trial isn't started."""
        ready = json.loads((record.world(self.out_dir) / READY).read_text(encoding="utf-8"))
        said, wires, tasks = ready["ready"], ready.get("wire") or {}, ready.get("tasks") or {}
        want = {side: self.world_endpoint(side) for side in self.served}
        channels = {side: self.world_tasks(side) for side in self.served}
        if not self.multi:  # a lone solver's are said bare
            said, tasks = ({"robot": said} if self.served else {}), ({"robot": tasks} if tasks else {})
        if (said or {}) != want:
            raise RuntimeError(f"the world served {said}, not each served side's own endpoint {want}")
        if tasks != channels:
            raise RuntimeError(f"the world served the task channels {tasks}, not each served side's own {channels}")
        if not self.multi:
            return
        for side in self.served:
            if side not in self.world_nets:
                continue
            where = list((wires.get(side) or {}).values())
            if self.wire and (not where or any(f"//{self.robot_host(side)}:" not in w for w in where)):
                raise RuntimeError(f"the world bound side {side}'s wire at {where}, not at its address on the side's "
                                   f"network {self.robot_host(side)}")

    # ------------------------------------------------------------------------------------------------ in its turn
    def box(self, side: str = "robot") -> str:
        """A side's box, running: its container's name, for its solver's command (rtb/box/solver.py). On the
        real-time host the trial made it in the robots' boot (`_set_up_realtime`); elsewhere it is started now, once.
        It is removed with the trial."""
        self._require("box")
        if side not in self.boxes:
            raise ValueError(f"side {side!r} has no box: {self.players.get(side, 'no such side')} plays it")
        if self.boxes[side] not in self.agents:
            self._start_box(side)
        return self.boxes[side]

    def start_clock(self) -> None:
        """Start a clock that waits for a first word, for every side at once (the module's text): `hello` on each
        served side's endpoint, from inside the world's container, where only RTB's programs run. The real-time
        host's started at the ready line, and a world the house alone plays in started its own."""
        self._require("start_clock")
        if not isinstance(self.life.state, L.Held):
            return
        hellos = "; ".join(f"BridgeClient('{self.world_endpoint(side)}', timeout_ms=20000).ask('hello')"
                           for side in self.served)
        docker_cli.docker("exec", self.world, WORLD_PYTHON, "-c",
                          f"from rtb.core.bridge_client import BridgeClient; {hellos}", timeout=30.0)
        self.life.to(L.Running(1))

    def run(self, command: list[str], *, side: str = "robot", stdin: str | None = None, env: dict | None = None,
            timeout_s: float = 600.0) -> subprocess.CompletedProcess:
        """Run `command` in a side's box, in `/work`, with extra `env`, and wait for it: a test's, or a probe's;
        a solver's own run is rtb/box/solver.py's `run`."""
        box = self.box(side)
        extra = [arg for k, v in (env or {}).items() for arg in ("-e", f"{k}={v}")]
        done = subprocess.run(["docker", "exec", "-i", "-w", WORK, *extra, box, *command],  # bytes in: a text pipe on
                              input=None if stdin is None else stdin.encode("utf-8"),  # Windows writes CRLF
                              capture_output=True, timeout=timeout_s, **APART)
        return subprocess.CompletedProcess(done.args, done.returncode, done.stdout.decode("utf-8", "replace"),
                                           done.stderr.decode("utf-8", "replace"))

    def stop(self) -> None:
        """Stop the trial, as its owner (rtb/core/bridge.py): a test bed's end on Ctrl-C. It is no solver's close,
        and the world writes its result all the same, which says so (`stopped_by`). Its `python -m rtb.trial` is the
        container's first process, so the signal is its own; a world that has stopped refuses it."""
        self._require("stop")
        docker_cli.docker("kill", "--signal", "TERM", self.world, check=False, timeout=STEP_S)

    def result(self, wait_s: float = 60.0) -> dict | None:
        """The world's result, once it has written it (after the last close and the hold window, or the limit). Once
        it's in, the trial's verdict too (the module's text): each solver's side's cut on the real-time host (its
        delay, `cut_delay_s`: a lone solver's a number, a match's by side) and the disk's, from a look begun after it
        (`Watch.judge`), with the watch's slowest look (`disk_look_s`) and the solver's failures it found (`scored`),
        and `void` when either found the trial void. None while there's no result in `wait_s` (the trial still open),
        or of a world that stopped with none, whose ending is then `ended`: a void only when memory ran out
        (`memory_killed`), since the world's is RTB's own and no solver's doing, or its container was removed under
        it (`world_gone`), which no solver can do, and not when it crashed, which a solver may have caused. Judged
        once, and asked again it is the result it was. A judging that fails is `Unjudged`, and judged nothing: asked
        again, it judges again."""
        if isinstance(self.life.state, L.Judged):
            return self.life.state.result
        self._require("result")
        path = record.world(self.out_dir) / RESULT
        deadline, ask_docker = time.monotonic() + wait_s, time.monotonic() + RESULT_LOOK_S
        while not path.exists() and time.monotonic() < deadline:
            if time.monotonic() >= ask_docker:  # a world that has stopped with none will never write one
                ask_docker = time.monotonic() + RESULT_LOOK_S
                if isinstance(self._look_at_world(), Stopped):
                    break
            stopping.sleep(0.2)
        world = None if path.exists() else self._look_at_world()  # before the result is looked for the last time
        result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if result is None:
            self.ended = world if isinstance(world, Stopped) else None
            void = self._watch.void
            if void is None and isinstance(world, Stopped) and world.gone:
                void = {"failure": WorldGone.failure, "why": gone_why("it wrote a result")}
            if void is None and world is not None and world.oom_killed:
                void = {"failure": WorldKilled.failure, "why": killed_why("it wrote a result")}
            self._judged_before = None if void is None else {"void": void}
            return self._judged_before
        try:
            judged = self._judge(dict(result))
        except Exception as e:
            raise Unjudged(e, result, self._watch.void, self._watch.scored) from e
        if isinstance(self.life.state, L.Held):  # a clock that waited for a first word, and had it from a solver
            self.life.to(L.Running(1))
        self.life.to(L.Judged(judged), **({"void": judged["void"]["failure"]} if judged.get("void") else {}))
        return judged

    def over(self) -> bool:
        """Whether the world is done with the solvers: its result is written (after the last close and its window, or
        the limit), or it has stopped with none. What a solver does from then on changes nothing (rtb/trial/play.py
        gives each still running a grace, then stops it). Docker is asked at most every RESULT_LOOK_S."""
        if (record.world(self.out_dir) / RESULT).exists():
            return True
        if time.monotonic() < self._world_asked + RESULT_LOOK_S:
            return False
        self._world_asked = time.monotonic()
        return isinstance(self._look_at_world(), Stopped)

    def _judge(self, result: dict) -> dict:
        """The world's `result`, with the trial's verdict (`result`)."""
        cuts = any(s in self.computers for s in self.boxed)  # a side with no box has nothing to cut off
        delays = self._judge_cuts() if cuts else {}
        void, scored, slowest = self._watch.judge()
        result.update(disk_look_s=slowest, scored=scored,
                      **({"cut_delay_s": delays if self.multi else delays["robot"]} if cuts else {}))
        compute, killed = self._compute()  # each box's own compute, beside its share; a kill under its limit voids
        result.update(compute=compute)
        void = void or killed
        return result if void is None else {**result, "void": void}

    def attach_command(self, image: str | None = None, side: str | None = None) -> list[str]:
        """A test bed's `docker run` for a tool's container (the module's text): on its side's network with the way
        out the trial has, the box's volume, `ROBOT_HOST` and the rest of what a solver's box has (`_env`,
        `_box_args`: the same share), in `image` (RTB's own box image by default, which has each product's client
        library and `rtb-task`); a shell, as the image's entrypoint runs one with no command. It is the trial's box, by its labels
        (`_box_labels`): the keeper puts it where boxes run and removes it with the trial."""
        self._require("attach_command")
        side = side or self.tooled[0]
        return ["docker", "run", "--rm", "-it", "--network", self.networks[side],
                *self._box_args(side), *self._box_labels(side), *self._env(side), image or self.images[side]]

    # ------------------------------------------------------------------------------------------------ the end
    def _keep_works(self) -> None:
        for side, box in self.boxes.items():
            if box in self.agents:
                self._keep_work(box, record.solver(self.out_dir, side))

    def _keep_work(self, box: str, folder: Path) -> None:
        """A box's `/work`, as its solver left it, into `folder`/work (rtb/trial/boxes.py)."""
        from .boxes import keep_work_bounded

        keep_work_bounded(box, folder, work_dir=WORK, max_bytes=WORK_KEEP_BYTES, timeout_s=WORK_KEEP_S)

    def _let_go_of_networks(self) -> None:
        """A test bed's tool of the user's own making (its own `docker run`) may be on the network still; it is not
        the trial's to remove, so it is taken off the network, which can then go."""
        for side in self.tooled:
            for name in self._on_network(side):
                say(f"{name} is still on the trial's network {self.networks[side]}: taken off it (it keeps running)")
                docker_cli.docker("network", "disconnect", "-f", self.networks[side], name, check=False, timeout=STEP_S)

    def _on_network(self, side: str) -> list[str]:
        """The containers on a side's network now (STEP_S at the most: none, if Docker gives no answer)."""
        try:
            return docker_cli.docker("network", "inspect", "-f", "{{range .Containers}}{{.Name}} {{end}}",
                                     self.networks[side], check=False, timeout=STEP_S).split()
        except subprocess.TimeoutExpired:
            return []

    def _let_world_close(self) -> None:
        """Stop a world that has written its result, and wait for it to exit: SIGTERM ends its linger, and it closes
        its camera in its own time, up to CLOSE_TIMEOUT_S. Removed at once, it lost the last frame its camera was
        recording (a LeKiwi run kept 21 front frames and 20 wrist ones, the last without its index line)."""
        if not (record.world(self.out_dir) / RESULT).exists():
            return
        try:
            docker_cli.docker("stop", "-t", f"{CLOSE_TIMEOUT_S:g}", self.world, check=False,
                              timeout=CLOSE_TIMEOUT_S + STEP_S)
            code = docker_cli.docker("wait", self.world, check=False, timeout=STEP_S)
        except subprocess.TimeoutExpired:
            return
        self.world_exit = int(code) if code.isdigit() and int(code) < 128 else None  # 137: killed, not ended

    def _end_programs(self) -> None:
        """Every program still running in each box that ran, ended (rtb/box/solver.py's `end_programs`): the trial is
        over, so what its solver left running can change nothing now, and it writes nothing more to `/work` and calls
        the internet no more while the rest of the trial is kept and removed."""
        failed = [f"{box}: {why}" for box in list(self.agents) if (why := end_programs(box)) is not None]
        if failed:
            raise RuntimeError("; ".join(failed))  # said, and kept in teardown.log (`run_step`)

    def _give_back(self) -> None:
        """Each box's logins read once more, now that nothing runs in it (`_end_programs`), and given back where they
        changed since its solver's run gave them back (rtb/box/login.py): a program the solver left running could
        refresh one after that, and its refresh spends the copy this machine holds. Until 2 December 2026 only the
        run's end read them, and such a refresh was lost."""
        for side, lent in self.lent.items():
            self.given_back[side] = login.give_back(lent)

    def _keep_fragments(self) -> None:
        """The IP fragments each box took in, as it goes (`fragments`), of each that ran."""
        for side, box in self.boxes.items():
            if box in self.agents and (fragments := _reassembled(box)) is not None:
                self.fragments[side] = fragments

    def teardown_bound_s(self) -> float:
        """How long the end (`__exit__`) takes at the most: every Docker command of it is bounded (STEP_S; a world's
        close, CLOSE_TIMEOUT_S more; a box's `/work`, WORK_KEEP_S), none waits on a container that has stopped, and
        each thing said to the keeper is bounded too, its removing among them (REMOVE_S)."""
        close = CLOSE_TIMEOUT_S + 2 * STEP_S if (record.world(self.out_dir) / RESULT).exists() else 0.0
        logs = (3 + len(self.agents) + len(self.proxies)) * STEP_S  # the world's and the proxies', the boxes' fragments
        works = len(self.agents) * (WORK_KEEP_S + STEP_S)
        ends = len(self.agents) * 3 * END_S  # each box's programs ended: two `docker exec`s, a kill
        gives = sum(len(lent.given) for lent in self.lent.values()) * login.STEP_S  # each login read once more
        stack = self.stack.stop_bound_s() if self._made_of(Made.STACK) else 0.0
        # a test bed's look at its network and each container on it now taken off it (its user's lingering tools are
        # among them; this look a STEP_S more)
        lingering = sum(len(self._on_network(side)) + 1 for side in self.tooled) if self._made_of(Made.NETWORK) else 0
        return close + logs + works + ends + gives + stack + (1 + lingering) * STEP_S + 2 * KEEPER_SAY_S + REMOVE_S

    def _what(self) -> tuple[What, float | None]:
        """The current trial's keeper feedback, including any required stack evidence."""
        judged = self.life.state.result if isinstance(self.life.state, L.Judged) else self._judged_before
        return evidence.completion(judged, self.stack.what() if self._made_of(Made.STACK) else None)

    _judged_before: dict | None = None  # the result it was judged with, kept through its end

    def __exit__(self, *exc) -> None:
        """The trial left (the class's text): every program still running in its boxes ended; its world closed and
        its logs kept; each box's `/work` and each proxy's log kept; the keeper told what it came to; its stack
        stopped (the world's container, the robots' and their volumes, their logs kept first); then everything else
        it made removed by the keeper, by the trial's labels (the containers, the volumes, which those mount, and the
        networks, which they were on), and its room let go; and what the keeper measured of it kept in its folder:
        then it is `Gone`. The keeper removes a few trials'
        things at a time (rtb/keeper/cleaning.py), so trials that end together are not all removed at once; the world
        is closed and the logs are kept before that wait. Each step runs whether or not the ones before it failed (a
        failure is said, and kept in `teardown.log`), and the whole of it is shielded from signals
        (rtb/hosts/teardown.py): it runs to its end however its owner is stopped, `teardown_bound_s` at the most.
        Should it not (the process killed), the keeper hears the line close and removes the trial's things itself."""
        with shielded(lambda: None if self._leaving or self.life.gone  # nothing to say: left already
                      else f"the trial's containers, volumes and networks ({self.out_dir.name})",
                      self.teardown_bound_s):  # first, before anything: a signal between them left it all
            if self._leaving or self.life.gone:  # left already: a failed `__enter__` leaves through here
                return
            self._leaving = True
            if isinstance(self.life.state, L.Judged):
                self._judged_before = self.life.state.result
            log, line = record.machine(self.out_dir) / "teardown.log", self.line
            log.parent.mkdir(parents=True, exist_ok=True)

            def keep_proxy_logs() -> None:
                for side, proxy in self.proxies.items():
                    if (Made.PROXY, proxy) in self._made:
                        kept = record.solver(self.out_dir, side) / "proxy.log"
                        kept.parent.mkdir(parents=True, exist_ok=True)
                        kept.write_text(docker_cli.logs(proxy), encoding="utf-8")

            def stop_stack() -> None:
                if self._made_of(Made.STACK):
                    self.stack.stop()

            def remove() -> None:
                _, left = line.remove(timeout_s=REMOVE_S)
                if left:
                    report = f"the keeper could not remove all of the trial's things: {'; '.join(left)}\n"
                    with open(log, "a", encoding="utf-8") as f:
                        f.write(report)
                    say(report)

            def keep_measured() -> None:  # after its containers went: their samplers' last lines
                for under in {self.tag, *([self.stack.tag] if self._made_of(Made.STACK) else [])}:
                    line.keep(record.machine(self.out_dir), under)

            def keep_world_log() -> None:  # in its record's `world/`, which a world that never started did not make
                kept = record.world(self.out_dir) / "world.log"
                kept.parent.mkdir(parents=True, exist_ok=True)
                kept.write_text(docker_cli.logs(self.world), encoding="utf-8")

            # the world's log is the stack's to keep on the real-time host, which knows whether its world was made
            world_log = [] if self.realtime is not None else [keep_world_log]
            try:
                for step in (self._end_programs, self._give_back, self._let_world_close, *world_log,
                             self._keep_fragments,
                             keep_proxy_logs,
                             self._watch.end):
                    run_step(step, log)
                if line is None:  # it never had room: nothing of it was made
                    return
                for step in (self._keep_works, lambda: line.ended(*self._what()), stop_stack,
                             self._let_go_of_networks, remove, keep_measured, line.close):
                    run_step(step, log)
            finally:
                self.life.to(L.Gone())
