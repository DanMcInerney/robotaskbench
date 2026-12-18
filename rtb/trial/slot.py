"""Standing slots, in-slot soft reset, and pre-warmed standby pool (`rtb/trial/slot.py`).

Instead of creating and destroying 5–6 containers, a network, a fenced proxy, tmpfs volumes, and `tc netem` sidecars
for every trial (~12 s start + ~10 s teardown), a `StandingSlot` keeps the network, fenced proxy, world process
(with hot `MjModel` cache and renderer link), and standing robot container (`launcher.py --standing`) alive across
trials. Only the solver's box (`rtb-agent-<tag>`) is created fresh per trial so every solver starts in a spotless
container with zero cross-trial leakage.

Between trials, `slot_world.py` cleanly closes `Host` (triggering an in-slot soft reset in `launcher.py --standing`:
killing and reaping all unit process groups and wiping `/dev` nodes, `/etc/ld.so.preload`, `/dev/shm`, and `/tmp`)
and wipes `/out`, `/run/rtb`, and `/run/rtb-box`. A `SlotPool` pre-warms idle slots asynchronously to the `RTB_HOLD`
barrier ("switched on, at rest" at `t = 0.0`), dropping real-time robot start latency (e.g. TurtleBot3) from ~12 s
to ~1 s on any Linux host.
"""

from __future__ import annotations

import atexit
import io
import json
import os
import shlex
import shutil
import socket
import subprocess
import tarfile
import threading
import time
import uuid
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from contextvars import copy_context
from dataclasses import asdict, dataclass
from pathlib import Path

from .. import record
from ..box import login, network, scrub
from ..box import solver as box
from ..box.network import WayOut
from ..box.solver import Solver, live_transcript
from ..box.task import first_task
from ..core import stopping
from ..core.case import load_case
from ..core.case_arg import CaseArg
from ..core.categories import has_camera
from ..core.ending import READY, RESULT, MachineUnready, Stopped
from ..core.pairs import case_for, na_result
from ..core.paths import cache_root
from ..hosts import docker_cli, gpus
from ..hosts.docker_cli import APART, LABEL, STEP_S
from ..hosts.room import NoAnswer, NoRoom, TooSmall
from ..hosts.realtime import (
    AGENT_SET,
    BOOTED,
    CAMERA,
    CUT,
    CUT_DONE,
    HOLD,
    LAUNCHER,
    MACHINE,
    PYTHON,
    ROBOT_CPU,
    ROOT,
    STACK,
    WORLD_OUT,
    canary,
    cgsample,
    evidence,
    gate,
)
from ..hosts.realtime.asks import CameraAsk, ask_of
from ..install import images as _images
from ..keeper import client as keeper
from ..keeper import placing as keeper_placing
from ..keeper.measuring import CANARY as KEEPER_CANARY
from ..keeper.wire import BOX, KEEPER, OTHER, PART, ROBOT, SLOT as SLOT_ID_LABEL, WORLD
from ..kits.wire import camera_stream, has_wire
from ..kits.wire import link as robot_link
from ..kits.wire import realtime as robot_realtime
from ..moves import no_move, refused
from ..record import prepare as prepare_record
from ..record import solver as solver_folder
from ..render import start as renderer
from . import play as P
from . import trial as T
from .boxes import keep_work_bounded
from .classify import classify
from .stack import CAMERA_VOLUME_SIZE, ROBOT_LOG, VOLUME_SIZE, realtime_args


def ready_file(out: Path) -> Path:
    return record.world(out) / READY


def result_file(out: Path) -> Path:
    return record.world(out) / RESULT

SLOT_DIR_IN = "/slot"
SLOT_SOCK_NAME = "world.sock"
SLOT_READY_S = 60.0
BOOT_WAIT_S = 180.0
SLOT_CLEAN_TIMEOUT_S = 30.0
MONITOR_PERIOD_S = 1.0
SLOT_PID_LABEL = "robotaskbench.slot_pid"
_SWEPT_DEAD_SLOTS = False
_SWEEP_LOCK = threading.Lock()


def _slots_root() -> Path:
    return cache_root() / "slots"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def sweep_dead_slots(*, force: bool = False) -> list[str]:
    """Best-effort cleanup of standing-slot Docker resources left behind by killed RTB processes on this host."""
    global _SWEPT_DEAD_SLOTS
    with _SWEEP_LOCK:
        if _SWEPT_DEAD_SLOTS and not force:
            return []
        _SWEPT_DEAD_SLOTS = True
    dead_ids: set[str] = set()
    for kind, cmd in (
        ("container", ("ps", "-a", "--filter", f"label={SLOT_PID_LABEL}", "--format",
                       f'{{{{.Label "{SLOT_ID_LABEL}"}}}}\t{{{{.Label "{SLOT_PID_LABEL}"}}}}')),
        ("network", ("network", "ls", "--filter", f"label={SLOT_PID_LABEL}", "--format",
                     f'{{{{.Label "{SLOT_ID_LABEL}"}}}}\t{{{{.Label "{SLOT_PID_LABEL}"}}}}')),
        ("volume", ("volume", "ls", "--filter", f"label={SLOT_PID_LABEL}", "--format",
                    f'{{{{.Label "{SLOT_ID_LABEL}"}}}}\t{{{{.Label "{SLOT_PID_LABEL}"}}}}')),
    ):
        try:
            out = docker_cli.docker(*cmd, check=False, timeout=STEP_S)
        except (OSError, subprocess.SubprocessError):
            continue
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            sid, spid = parts[0].strip(), parts[1].strip()
            if not sid or not spid.isdigit():
                continue
            if not _pid_alive(int(spid)):
                dead_ids.add(sid)
    for sid in sorted(dead_ids):
        for cname in (f"rtb-slot-robot-{sid}", f"rtb-slot-world-{sid}", f"rtb-slot-proxy-{sid}"):
            docker_cli.docker("rm", "-f", cname, check=False, timeout=STEP_S)
        for vname in (f"rtb-slot-cam-{sid}", f"rtb-slot-rt-{sid}", f"rtb-slot-box-{sid}"):
            docker_cli.docker("volume", "rm", "-f", vname, check=False, timeout=STEP_S)
        docker_cli.docker("network", "rm", f"rtb-slot-net-{sid}", check=False, timeout=STEP_S)
        try:
            slot_dir = _slots_root() / sid
            if slot_dir.exists():
                _remove_tree_any(slot_dir)
        except OSError:
            pass
    return sorted(dead_ids)


def _rpc(sock_path: Path, message: dict, timeout_s: float = 60.0) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout_s)
        conn.connect(str(sock_path))
        conn.sendall((json.dumps(message) + "\n").encode("utf-8"))
        raw = b""
        while not raw.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            raw += chunk
    if not raw:
        raise RuntimeError(f"standing world closed {sock_path} without answering {message.get('op')}")
    return json.loads(raw.decode("utf-8"))


def _stop_world(sock_path: Path) -> dict:
    return _rpc(sock_path, {"op": "stop", "timeout_s": SLOT_CLEAN_TIMEOUT_S}, timeout_s=SLOT_CLEAN_TIMEOUT_S + 5)


def _wait_for_world(sock_path: Path, result: Path, timeout_s: float) -> dict:
    """Receive the world's final status even when the operator ends a standing episode early."""
    deadline = time.monotonic() + timeout_s
    try:
        while not result.exists():
            stopping.current().check()
            status = _rpc(sock_path, {"op": "status"}, timeout_s=5.0)
            if status.get("done") or time.monotonic() >= deadline:
                return status
            stopping.sleep(0.1)
    except stopping.Stopped:
        # The solver may have exited already. Signal the world too, then collect its partial record as usual.
        return _stop_world(sock_path)
    return _rpc(sock_path, {"op": "status"}, timeout_s=5.0)


def _remove_tree_any(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    if not path.exists():
        return
    subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--entrypoint", "rm", "-v",
         f"{path.parent}:/gone", _images.ref("world"), "-rf", f"/gone/{path.name}"],
        capture_output=True, timeout=60,
    )


def _container_id(name: str) -> str | None:
    try:
        cid = docker_cli.docker("inspect", "-f", "{{.Id}}", name, check=False, timeout=STEP_S)
        return cid.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class WarmSpec:
    """Identity of a pre-warmed episode parked at `RTB_HOLD` (`t = 0.0`) inside a standing slot."""

    case_ref: str
    seed: int
    player_kind: str  # "solver" or "house:<level>"
    camera: bool | None
    limit_s: float | None
    time_scale: float | None = None


@dataclass(frozen=True)
class _SlotMade:
    pass


@dataclass(frozen=True)
class _SlotIdle:
    pass


@dataclass(frozen=True)
class _SlotWarmed:
    spec: WarmSpec
    inputs: str  # resolved contents at staging, distinct from the pool lookup by name
    tag: str
    boot_s: float


@dataclass(frozen=True)
class _SlotPlaying:
    tag: str
    boot_s: float


@dataclass(frozen=True)
class _SlotClosed:
    pass


_SlotLifecycle = _SlotMade | _SlotIdle | _SlotWarmed | _SlotPlaying | _SlotClosed

_SLOT_NEXT: dict[type, frozenset[type]] = {
    _SlotMade: frozenset({_SlotIdle, _SlotClosed}),
    _SlotIdle: frozenset({_SlotWarmed, _SlotClosed}),
    _SlotWarmed: frozenset({_SlotIdle, _SlotPlaying, _SlotClosed}),
    _SlotPlaying: frozenset({_SlotIdle, _SlotClosed}),
    _SlotClosed: frozenset(),
}


def _slot_ask(case, robot: str, player: Solver | str, camera: bool, device: str | None = None) -> keeper.Ask:
    rt = robot_realtime(robot)
    is_solver = P.house_level(player) is None
    return ask_of(rt, rt.image if rt is not None else robot, world=case.world, renderers=int(camera),
                  cameras=CameraAsk.of(case) if camera else None, device=device,
                  boxes=(player.box_share,) if is_solver else (),
                  solver=player.box_key() if is_solver else None)


def _release(line: keeper.TrialLine | None) -> None:
    if line is not None:
        try:
            with suppress(OSError, NoAnswer, RuntimeError):
                line.remove()
        finally:
            line.close()


class StandingSlot:
    """One persistent slot for a single `(robot, way_out, camera)` signature.

    Owns:
      - persistent private network (`rtb-slot-net-<id>`)
      - persistent fenced proxy (`rtb-slot-proxy-<id>`, when `way_out.proxied`) with per-trial log slicing
      - persistent tmpfs volumes (`box_volume`, and `rt_volume` + `cam_volume` for realtime kits)
      - persistent warm world container (`rtb-slot-world-<id>`) running `rtb.trial.slot_world`
      - persistent standing robot container (`rtb-slot-robot-<id>`, for realtime kits) running `launcher.py --standing`
      - lightweight 1 Hz host telemetry feeder mirroring the keeper's stall canary and cgroup CPU/RAM stats into
        `/machine` so every standing-slot real-time trial is judged identically by `rtb/hosts/realtime/gate.py`
    """

    def __init__(self, robot: str, *, way_out: WayOut = WayOut(), camera: bool = True,
                 device: str | None = None, link: bool = True, options: dict | None = None,
                 place_gpu: bool = False):
        self.id = uuid.uuid4().hex[:8]
        self.robot = robot
        self.way_out = way_out
        self.camera = camera
        self.place_gpu = bool(place_gpu)
        self.options = dict(options or {})
        self.realtime = robot_realtime(robot)
        self.wire = has_wire(robot)
        self.link = robot_link(robot) if link else None
        self.camera_stream = camera_stream(robot, self.options) if (link and camera) else None
        self.device = device or (gpus.chosen() if camera else None)
        self._shared_renderer = False
        self._socket_created_ns: int | None = None

        self.root = (_slots_root() / self.id).resolve()
        self.out = self.root / "out"
        self.content = self.root / "content"
        self.machine = self.root / "machine"
        self.sock_path = self.root / SLOT_SOCK_NAME

        self.network = f"rtb-slot-net-{self.id}"
        self.proxy = f"rtb-slot-proxy-{self.id}"
        self.world = f"rtb-slot-world-{self.id}"
        self.robot_container = f"rtb-slot-robot-{self.id}"
        self.box_volume = f"rtb-slot-box-{self.id}"
        self.rt_volume = f"rtb-slot-rt-{self.id}"
        self.cam_volume = f"rtb-slot-cam-{self.id}"

        self.robot_ip: str = ""
        self.world_ip: str = ""
        self._robot_cgroup: str | None = None
        self._box_cgroup: str | None = None
        self._current_tag: str | None = None
        self._canary_src: Path | None = None
        self._canary_offset: int = 0
        self._canary_head: dict = {}
        self._canary_wrote_head: bool = False
        self._monitor_stop = threading.Event()
        self._monitor_thread: threading.Thread | None = None

        self._proxy_log_lines = 0
        self._lock = threading.RLock()
        self._state: _SlotLifecycle = _SlotMade()
        ref = weakref.ref(self)

        def _cleanup_at_exit() -> None:
            inst = ref()
            if inst is not None and not isinstance(inst._state, (_SlotMade, _SlotClosed)):
                try:
                    inst.close()
                except Exception:  # noqa: BLE001
                    pass

        self._atexit_fn = _cleanup_at_exit
        atexit.register(_cleanup_at_exit)

    def _slot_labels(self) -> list[str]:
        return ["--label", f"{SLOT_ID_LABEL}={self.id}", "--label", f"{SLOT_PID_LABEL}={os.getpid()}"]

    def _to(self, state: _SlotLifecycle) -> None:
        if type(state) not in _SLOT_NEXT[type(self._state)]:
            raise no_move("StandingSlot", self._state, state)
        self._state = state

    @property
    def warmed_spec(self) -> WarmSpec | None:
        return self._state.spec if isinstance(self._state, _SlotWarmed) else None

    def start(self) -> StandingSlot:
        """Build and start all standing resources ONCE for this slot."""
        with self._lock:
            if isinstance(self._state, _SlotClosed):
                raise refused("StandingSlot", "start", self._state)
            if not isinstance(self._state, _SlotMade):
                return self
            return self._start_locked()

    def _start_locked(self) -> StandingSlot:
        sweep_dead_slots()
        T.build(robot=self.robot)
        # Restrict slot root to owner-only (0o700) so other host users cannot traverse to world.sock
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        for d in (self.out, self.content, self.machine):
            d.mkdir(parents=True, exist_ok=True)
            os.chmod(d, 0o777)

        # Ensure the machine keeper is up so its machine-wide SCHED_FIFO stall canary is running.
        try:
            keeper.ensure()
            self._canary_src = keeper.folder() / KEEPER_CANARY
        except Exception:  # noqa: BLE001 (slot can still run on environments without a keeper)
            self._canary_src = None
        if self._canary_src is not None:
            (self.machine / canary.OUT).touch()

        slot_labels = self._slot_labels()
        measured = ["--label", f"{KEEPER}={keeper.ident()}"]
        try:
            # 1. Persistent private network
            T.make_network(self.network, labels=slot_labels)

            # 2. Persistent tmpfs volumes
            docker_cli.docker("volume", "create", "--driver", "local", "--opt", "type=tmpfs", "--opt", "device=tmpfs",
                              "--opt", "o=size=16m,mode=0755", "--label", f"{LABEL}={self.box_volume}",
                              *slot_labels, self.box_volume)
            rt_mounts: list[str] = []
            if self.realtime is not None:
                for vol, size in ((self.rt_volume, VOLUME_SIZE), (self.cam_volume, CAMERA_VOLUME_SIZE)):
                    docker_cli.docker("volume", "create", "--driver", "local", "--opt", "type=tmpfs",
                                      "--opt", "device=tmpfs", "--opt", f"o=size={size},mode=0755",
                                      "--label", f"{LABEL}={vol}", *slot_labels, vol)
                rt_mounts = [
                    "--mount", f"type=volume,source={self.rt_volume},target={ROOT}",
                    "--mount", f"type=volume,source={self.cam_volume},target={ROOT}/{CAMERA}",
                ]

            # 3. Persistent fenced proxy (when proxied)
            if self.way_out.proxied:
                self._start_proxy()

            # 4. Persistent warm world container
            if self.camera:
                drawn = renderer.place_world_args(self.device) if self.place_gpu else renderer.world_args(self.device)
                self._shared_renderer = any(a.startswith(f"{renderer.SOCKET}=") for a in drawn)
            else:
                drawn = []
            world_net = ["--network", "none"] if self.realtime is not None else ["--network", self.network]
            rt_args = realtime_args(self.realtime) if self.realtime is not None else []
            from ..core.root import REPO

            mcache = (REPO / "assets" / "cache" / "menagerie").resolve()
            menagerie_mount = ["-v", f"{mcache}:/rtb-menagerie:ro"] if mcache.is_dir() else []
            docker_cli.run_container(
                self.world, "--pull", "never", "--label", f"{LABEL}={self.world}", *slot_labels,
                *measured, "--label", f"{PART}={WORLD}",
                *world_net, "--memory", "4g",
                "-v", f"{self.root}:{SLOT_DIR_IN}",
                "-v", f"{self.out}:{WORLD_OUT}",
                "-v", f"{self.content}:/rtb-content:ro",
                "-v", f"{self.machine}:{MACHINE}:ro",
                *menagerie_mount,
                "--mount", f"type=volume,source={self.box_volume},target={T.WORLD_BOX}",
                *rt_mounts, *rt_args, *drawn,
                "-e", "OMP_NUM_THREADS=1", "-e", "PYTHONPATH=/rtb",
                "--entrypoint", T.WORLD_PYTHON, _images.ref("world"),
                "-m", "rtb.trial.slot_world", f"{SLOT_DIR_IN}/{SLOT_SOCK_NAME}",
            )
            if self.realtime is None:
                self.world_ip = docker_cli.docker(
                    "inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{self.network}").IPAddress}}}}',
                    self.world,
                )
                self.robot_ip = self.world_ip
                if self.link is not None:
                    self._shape(self.world)

            # 5. Persistent standing robot container (`launcher.py --standing`) for real-time kits
            if self.realtime is not None:
                robot_image = _images.ref(self.realtime.image)
                limits = ["--cpus", str(self.realtime.cpus), "--memory", self.realtime.memory,
                          "--memory-swap", self.realtime.memory, "--pids-limit", str(self.realtime.pids), *ROBOT_LOG]
                docker_cli.run_container(
                    self.robot_container, "--pull", "never", "--label", f"{LABEL}={self.robot_container}", *slot_labels,
                    *measured, "--label", f"{PART}={ROBOT}", "--network", self.network, *limits, "--user", "root",
                    "--mount", f"type=volume,source={self.rt_volume},target={ROOT}",
                    "--mount", f"type=volume,source={self.cam_volume},target={ROOT}/{CAMERA},readonly",
                    *self.realtime.docker_args, "--entrypoint", PYTHON, robot_image,
                    "-I", LAUNCHER, ROOT, "--standing",
                )
                self.robot_ip = docker_cli.docker(
                    "inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{self.network}").IPAddress}}}}',
                    self.robot_container,
                )
                if self.link is not None:
                    self._shape(self.robot_container)
                if cid := _container_id(self.robot_container):
                    self._robot_cgroup = cgsample.find(cid)

            # 6. Wait for warm world socket to answer `ping`
            deadline = time.monotonic() + SLOT_READY_S
            while True:
                if self.sock_path.exists():
                    try:
                        if _rpc(self.sock_path, {"op": "ping"}, timeout_s=5.0).get("ok"):
                            break
                    except OSError:
                        pass
                if time.monotonic() > deadline:
                    raise RuntimeError(f"standing world {self.world} did not open {self.sock_path} in {SLOT_READY_S:g} s")
                time.sleep(0.05)

            # 7. Start 1 Hz host telemetry mirror (keeper canary + robot/box cgroup CPU/RAM)
            self._monitor_stop.clear()
            self._monitor_thread = threading.Thread(target=self._monitor_loop, name=f"rtb-slot-mon-{self.id}",
                                                    daemon=True)
            self._monitor_thread.start()

            self._to(_SlotIdle())
            return self
        except BaseException:
            self.close()
            raise

    def _monitor_loop(self) -> None:
        """Mirror keeper's machine-wide stall canary and sample standing robot + active box cgroups at 1 Hz."""
        while not self._monitor_stop.is_set():
            self._tick_canary()
            self._tick_cgroups()
            self._monitor_stop.wait(MONITOR_PERIOD_S)

    def _tick_canary(self) -> None:
        src = self._canary_src
        if src is None or not src.exists():
            return
        try:
            size = src.stat().st_size
            if size < self._canary_offset:
                self._canary_offset = 0
            with open(src, "rb") as f:
                if self._canary_offset == 0 and size > 4096:
                    # Read first line for header metadata, then seek near tail so we don't replay hours of old lines
                    first_line = f.readline()
                    try:
                        head = json.loads(first_line.decode("utf-8", "replace"))
                        self._canary_head = {k: head[k] for k in ("cpus", "period_ms", "priority") if k in head}
                    except ValueError:
                        pass
                    f.seek(max(0, size - 4096))
                    f.readline()  # align to line boundary
                    self._canary_offset = f.tell()
                else:
                    f.seek(self._canary_offset)
                fresh = f.read()
        except OSError:
            return
        whole, _, _ = fresh.rpartition(b"\n")
        if not whole:
            return
        self._canary_offset += len(whole) + 1
        lines = []
        for raw in whole.decode("utf-8", "replace").splitlines():
            try:
                item = json.loads(raw)
                if isinstance(item, dict):
                    lines.append(item)
            except ValueError:
                continue
        if not lines:
            return
        if not self._canary_head:
            self._canary_head = {k: lines[0][k] for k in ("cpus", "period_ms", "priority") if k in lines[0]}
        dest = self.machine / canary.OUT
        try:
            with open(dest, "a", encoding="ascii") as out:
                for line in lines:
                    if not self._canary_wrote_head:
                        line = {**self._canary_head, **line}
                        self._canary_wrote_head = True
                    out.write(json.dumps(line) + "\n")
        except OSError:
            pass

    def _tick_cgroups(self) -> None:
        tag = self._current_tag
        if not tag:
            return
        now = round(time.time(), 3)
        sample_dir = self.machine / tag
        if self._robot_cgroup:
            try:
                reading = cgsample.read(self._robot_cgroup)
                with open(sample_dir / ROBOT_CPU, "a", encoding="ascii") as f:
                    f.write(json.dumps({"t": now, **reading}) + "\n")
            except OSError:
                pass
        box_cg = self._box_cgroup
        if box_cg:
            try:
                reading = cgsample.read(box_cg)
                with open(sample_dir / cgsample.AGENT_CPU, "a", encoding="ascii") as f:
                    f.write(json.dumps({"t": now, **reading}) + "\n")
            except OSError:
                pass

    def _start_proxy(self) -> None:
        if self.way_out.anti_collusion:
            files = network.anti_collusion_files(self.way_out.reach, self.way_out.allow_hosts)
            written = " && ".join(f"printf %s {shlex.quote(text)} > {path}" for path, text in files.items())
            started = ["--entrypoint", "sh", _images.ref("proxy"), "-c",
                       f"{written} && exec tinyproxy -d -c {network.REACH_CONFIG}"]
        elif self.way_out.internet:
            started = [_images.ref("proxy"), network.HOME_CONFIG]
        else:
            written = " && ".join(f"printf %s {shlex.quote(text)} > {path}"
                                  for path, text in network.reach_files(self.way_out.reach).items())
            started = ["--entrypoint", "sh", _images.ref("proxy"), "-c",
                       f"{written} && exec tinyproxy -d -c {network.REACH_CONFIG}"]
        extra = ["--add-host", f"{network.HOST_NAME}:host-gateway"] if self.way_out.to_host else []
        docker_cli.docker(
            "run", "-d", "--name", self.proxy, "--label", f"{LABEL}={self.proxy}", *self._slot_labels(),
            "--pids-limit", "128", "--memory", "128m",
            "--sysctl", "net.ipv6.conf.all.disable_ipv6=1", "--sysctl", "net.ipv4.ip_forward=0", *extra,
            *started,
        )
        docker_cli.docker("network", "connect", "--alias", "proxy", self.network, self.proxy)
        upstreams = network.resolver_upstreams(docker_cli.docker("exec", self.proxy, "cat", "/etc/resolv.conf"))
        host_ip = (network.host_address(docker_cli.docker("exec", self.proxy, "cat", "/etc/hosts"))
                   if self.way_out.to_host else None)
        rules = network.fence_rules(upstreams, self.way_out, host_ip)
        script = " && ".join(shlex.join(["iptables", *rule]) for rule in rules)
        docker_cli.docker("run", "--rm", "--network", f"container:{self.proxy}", "--cap-add", "NET_ADMIN",
                          "--entrypoint", "sh", _images.ref("proxy"), "-c", script)
        self._proxy_log_lines = len(docker_cli.logs(self.proxy).splitlines())

    def _shape_script(self, dev: str = "eth0") -> str:
        if self.link is None:
            return ""
        if self.camera_stream is None:
            return shlex.join(["tc", "qdisc", "add", "dev", dev, "root", "netem", *self.link.netem()])
        return " && ".join(shlex.join(["tc", *args]) for args in T.shaping(self.link, self.camera_stream, dev))

    def _shape(self, container: str, dev: str = "eth0") -> None:
        script = self._shape_script(dev)
        if not script:
            return
        docker_cli.docker("run", "--rm", "--network", f"container:{container}", "--cap-add", "NET_ADMIN",
                          "--entrypoint", "sh", _images.ref("world"), "-c", script)

    def _robots_side(self, container: str) -> str:
        mac = docker_cli.docker(
            "inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{self.network}").MacAddress}}}}', container,
        )
        found = docker_cli.docker(
            "exec", container, "sh", "-c", f"grep -lix {shlex.quote(mac)} {T.NET_DEVICES}/*/address", check=False,
        ) if mac else ""
        names = [path[len(T.NET_DEVICES) + 1:-len("/address")] for path in found.split()
                 if path.startswith(f"{T.NET_DEVICES}/") and path.endswith("/address")]
        if len(names) != 1 or len(found.split()) != 1:
            raise RuntimeError(f"{container} hasn't one interface with its address on {self.network} ({mac!r}): {found!r}")
        return names[0]

    def healthy(self) -> bool:
        if isinstance(self._state, (_SlotMade, _SlotClosed)):
            return False
        w_state = docker_cli.state(self.world)
        if w_state is None or not w_state[0]:
            return False
        if self.realtime is not None:
            r_state = docker_cli.state(self.robot_container)
            if r_state is None or not r_state[0]:
                return False
        try:
            return bool(_rpc(self.sock_path, {"op": "ping"}, timeout_s=3.0).get("ok"))
        except OSError:
            return False

    def _stage_case(self, arg: CaseArg) -> str:
        return arg.stage_into(self.content)

    def _stage_robot(self, arg: CaseArg) -> str:
        """Stage an external imported robot package folder into `/rtb-content/` for standing slots."""
        import hashlib
        from ..core.case_arg import CONTENT_MOUNT
        from ..core.world import REPO

        p = Path(self.robot)
        if not p.exists():
            return self.robot
        rp = p.resolve()
        if not arg.in_repository:
            for dep_host, dep_rel in arg.relative_deps():
                if dep_host.resolve() == rp:
                    return f"{CONTENT_MOUNT}/{arg.digest()}/{dep_rel}"
        if rp.is_relative_to(REPO):
            rel = rp.relative_to(REPO)
            if not any(rel.parts[:len(pre)] == pre for pre in (("runs",), ("batches",), ("assets",), ("cases", "custom"))):
                return rel.as_posix()
        digest = hashlib.sha256(str(rp).encode("utf-8")).hexdigest()[:12]
        dst = self.content / f"robot-{digest}"
        if not dst.exists():
            shutil.copytree(rp, dst, dirs_exist_ok=True)
        return f"{CONTENT_MOUNT}/robot-{digest}"

    def _build_serve_argv(self, case_inside: str, seed: int, *, robot_inside: str | None = None,
                          player_is_house: bool, house_level: str, limit_s: float | None,
                          time_scale: float | None = None) -> list[str]:
        # As in Trial.serve_argv, the host owns trial.json even when the house plays.
        argv = [case_inside, "--robot", robot_inside or self.robot, "--seed", str(seed), "--sealed", "--run-dir", WORLD_OUT,
                "--first-request-timeout", str(T.FIRST_REQUEST_TIMEOUT_S), "--linger", str(T.LINGER_S)]
        if not self.camera:
            argv += ["--robot-opt", "camera=false"]
        argv += T.timing_args(limit_s, time_scale)
        if player_is_house:
            argv += ["--house", house_level]
        else:
            endpoint = T.REALTIME_ENDPOINT if self.realtime is not None else T.BRIDGE_ENDPOINT
            argv += ["--endpoint", endpoint, "--tasks", f"{T.WORLD_BOX}/{T.TASKS}"]
            if self.wire:
                wire_arg = f"{WORLD_OUT}/{CUT}" if self.realtime is not None else self.world_ip
                argv += ["--wire", wire_arg]
        return argv

    def _check_start(self, out_dir: Path | None) -> None:
        status = _rpc(self.sock_path, {"op": "status"}, timeout_s=10.0)
        if status.get("done"):
            stopped = Stopped.of(self.out, status.get("exit"), False)
            if out_dir is not None:
                self._copy_out(out_dir)
            raise stopped.start_error(status.get("error") or "")

    def warm(self, case_path: str | Path, seed: int, *, player_is_house: bool = False,
             house_level: str = "reference",
             limit_s: float | None = None, time_scale: float | None = None, out_dir: Path | None = None) -> float:
        """Prepare & pre-boot an episode inside this standing slot to the `RTB_HOLD` barrier (`t = 0.0`).

        Returns the boot duration in seconds. Subsequent `play()` with the matching spec skips boot completely.
        """
        with self._lock:
            if isinstance(self._state, (_SlotPlaying, _SlotClosed)):
                raise refused("StandingSlot", "warm", self._state)
            if isinstance(self._state, _SlotMade):
                self.start()
            elif isinstance(self._state, _SlotWarmed):
                self._to(_SlotIdle())
            st = _rpc(self.sock_path, {"op": "status"}, timeout_s=10.0)
            if st.get("running"):
                _stop_world(self.sock_path)
            cleaned = _rpc(self.sock_path, {"op": "clean"}, timeout_s=15.0)
            if not cleaned.get("ok"):
                raise RuntimeError(f"standing slot clean failed: {cleaned}")

            named = CaseArg.of(case_path)
            inputs = named.content_digest(robot=self.robot)
            case_inside = self._stage_case(named)
            robot_inside = self._stage_robot(named)
            if self.camera:
                T.prepare_camera(named.source, seed)
            if self._shared_renderer:
                self._socket_created_ns = renderer.ensure(self.device).stat().st_ctime_ns
            prepare_record(self.out, ("robot",))

            tag = uuid.uuid4().hex[:8]
            sample_dir = self.machine / tag
            sample_dir.mkdir(parents=True, exist_ok=True)
            (sample_dir / ROBOT_CPU).touch()
            self._current_tag = tag
            self._box_cgroup = None
            # Take one immediate sample so `robot_cpu.jsonl` has a baseline before boot finishes
            self._tick_canary()
            self._tick_cgroups()

            argv = self._build_serve_argv(case_inside, seed, robot_inside=robot_inside,
                                          player_is_house=player_is_house,
                                          house_level=house_level, limit_s=limit_s, time_scale=time_scale)
            env: dict[str, str] = {}
            if self.realtime is not None:
                env[HOLD] = "1"
                env[STACK] = tag

            began = time.monotonic()
            started = _rpc(self.sock_path, {"op": "start", "argv": argv, "env": env}, timeout_s=15.0)
            if not started.get("ok"):
                raise RuntimeError(f"standing slot start failed: {started}")

            # Wait for robot boot (realtime: `booted` written and parked in `hold()`; stepped: `ready.json` written)
            target_file = (self.out / BOOTED) if self.realtime is not None else ready_file(self.out)
            deadline = time.monotonic() + BOOT_WAIT_S
            while not target_file.exists():
                self._check_start(out_dir)
                if time.monotonic() > deadline:
                    raise TimeoutError(f"standing slot did not reach {target_file.name} in {BOOT_WAIT_S:g} s")
                stopping.sleep(0.02)

            boot_s = round(time.monotonic() - began, 3)
            spec = WarmSpec(
                case_ref=named.host_ref(),
                seed=seed,
                player_kind=f"house:{house_level}" if player_is_house else "solver",
                camera=self.camera,
                limit_s=limit_s, time_scale=time_scale,
            )
            self._to(_SlotWarmed(spec=spec, inputs=inputs, tag=tag, boot_s=boot_s))
            return boot_s

    def _give_login(self, to: str, directory: str = "~/.ssh", umask: str = "077") -> None:
        where = self.realtime.login
        deadline = time.monotonic() + T.LOGIN_WAIT_S
        while (looked := subprocess.run(["docker", "exec", self.robot_container, "test", "-f", f"{where}/ready"],
                                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                                        **APART)).returncode:
            if "is not running" in looked.stderr or "No such container" in looked.stderr:
                raise RuntimeError(f"the robot's container went before its login left the key: {looked.stderr.strip()}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"the robot's login left no key in {where} in {T.LOGIN_WAIT_S:g} s")
            time.sleep(0.25)
        key = docker_cli.docker("exec", self.robot_container, "cat", f"{where}/id_ed25519") + "\n"
        known = f"{self.robot_ip} {docker_cli.docker('exec', self.robot_container, 'cat', f'{where}/host_key.pub')}\n"
        for file, text in (("id_ed25519", key), ("known_hosts", known)):
            subprocess.run(["docker", "exec", "-i", to, "sh", "-c",
                            f"umask {umask} && mkdir -p {directory} && cat > {directory}/{file}"],
                           input=text.encode("ascii"), capture_output=True, check=True, **APART)

    def _start_box(self, trial_tag: str, solver: Solver, *,
                   line: keeper.TrialLine | None = None) -> tuple[str, str | None, login.Lent]:
        box_name = f"rtb-agent-{trial_tag}"
        share = solver.box_share
        env = {"ROBOT_HOST": self.robot_ip, "RTB_TASKS": T.BOX_TASKS, **self.way_out.env(self.robot_ip)}
        env_args = [arg for k, v in env.items() for arg in ("-e", f"{k}={v}")]
        dev_mount = ["-v", f"{Path(solver.mount).resolve()}:/opt/solver:ro"] if solver.mount else []
        box_labels = line.labels(BOX) if line is not None else []
        other_labels = line.labels(OTHER) if line is not None else []
        box_cpus = line.cpus(BOX) if line is not None else []
        other_cpus = line.cpus(OTHER) if line is not None else []
        docker_cli.docker(
            "run", "-d", "--name", box_name, "--network", self.network,
            "--label", f"{LABEL}={box_name}", *box_labels, *box_cpus, "--pids-limit", str(T.BOX_PIDS),
            "--log-driver", "none", *share.docker_args(),
            "--mount", f"type=volume,source={self.box_volume},target={T.BOX_RUN}",
            *dev_mount, "--cap-drop", "ALL", "--security-opt", "no-new-privileges", *env_args,
            box.image_of(solver), "sleep", "infinity",
        )
        # Copy ONLY `rtb-task` and create `/work` (identical to Trial._equip, zero extra files in box)
        program = (Path(__file__).resolve().parents[1] / "box" / "rtb_task.py").read_bytes()
        packed = io.BytesIO()
        with tarfile.open(fileobj=packed, mode="w") as tar:
            entry = tarfile.TarInfo(Path(T.TASK_COMMAND).name)
            entry.size, entry.mode = len(program), 0o755
            tar.addfile(entry, io.BytesIO(program))
        subprocess.run(["docker", "cp", "-", f"{box_name}:{Path(T.TASK_COMMAND).parent.as_posix()}"],
                       input=packed.getvalue(), capture_output=True, check=True, timeout=STEP_S, **APART)
        docker_cli.docker("exec", "-u", "0", box_name, "sh", "-c", f"mkdir -p {T.WORK} && chmod 1777 {T.WORK}",
                          timeout=STEP_S)
        cutter_name: str | None = None
        if self.realtime is not None:
            # Combine `tc netem` shaping + cut watcher into ONE container launch (saves ~350 ms per warm start!).
            cutter_name = f"rtb-cut-{trial_tag}"
            where = self._robots_side(box_name)
            shape_cmd = self._shape_script(where)
            cut_cmd = T.cutter_script(CUT, CUT_DONE)
            combined = f"{shape_cmd} && {cut_cmd}" if shape_cmd else cut_cmd
            docker_cli.run_container(
                cutter_name, "--label", f"{LABEL}={cutter_name}", *other_labels, *other_cpus,
                "--network", f"container:{box_name}", "--cap-add", "NET_ADMIN",
                "-v", f"{self.out}:/out", "-e", f"{T.CUT_IF}={where}", "--entrypoint", "sh",
                _images.ref("world"), "-c", combined,
            )
            if self.realtime.login:
                self._give_login(box_name)
        elif self.link is not None:
            self._shape(box_name)
        if self._current_tag:
            sample_dir = self.machine / self._current_tag
            (sample_dir / cgsample.AGENT_CPU).touch()
            if cid := _container_id(box_name):
                self._box_cgroup = cgsample.find(cid)
                self._tick_cgroups()
        lent = login.lend(solver.logins, box_name)
        return box_name, cutter_name, lent

    def _judge_cut(self, out_dir: Path, cutter_name: str) -> tuple[float | None, dict | None]:
        mark = T._boot_time(self.out / CUT)
        if mark is None:
            return None, None
        deadline = time.monotonic() + T.CUT_GONE_S
        while (done := T._cut_done(self.out / CUT_DONE)) is None and time.monotonic() < deadline:
            time.sleep(T.CUT_LOOK_S)
        missed = {"failure": "cut_missed", "container": "cutter", "name": cutter_name}
        if done is None:
            return None, {**missed, "why": f"the cutter hadn't cut {T.CUT_GONE_S:g} s after the world's result"}
        at, how = done
        delay = round(at - mark, 3)
        record.machine(out_dir).mkdir(parents=True, exist_ok=True)
        (record.machine(out_dir) / "cut.json").write_text(json.dumps({"delay_s": delay, "how": how}), encoding="utf-8")
        if how is T.CutHow.FAILED:
            return delay, {**missed, "why": "the cutter couldn't take the box's interface down"}
        if delay > T.CUT_WAIT_S:
            return delay, {**missed, "why": f"the cut took {delay:g} s, past {T.CUT_WAIT_S:g} s"}
        return delay, None

    def _slice_proxy_log(self, dest: Path) -> str:
        if not self.way_out.proxied:
            return ""
        all_lines = docker_cli.logs(self.proxy).splitlines()
        new_lines = all_lines[self._proxy_log_lines:]
        self._proxy_log_lines = len(all_lines)
        text = ("\n".join(new_lines) + "\n") if new_lines else ""
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        return text

    def _copy_out(self, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        for item in list(self.out.iterdir()):
            target = dest / item.name
            if item.is_dir():
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
        if self._current_tag:
            src_m = self.machine / self._current_tag
            dst_m = record.machine(dest)
            dst_m.mkdir(parents=True, exist_ok=True)
            for fname in (ROBOT_CPU, cgsample.AGENT_CPU):
                p = src_m / fname
                if p.exists() and p.stat().st_size > 0:
                    shutil.copy2(p, dst_m / fname)

    def _apply_keeper_cpus(self, line: keeper.TrialLine | None, *, up: bool = False) -> None:
        """Apply keeper CPU placement and robot scheduling shares onto standing world & robot containers."""
        if line is None or not line.room:
            return
        try:
            world_cpus = line.room.get("worlds") if up else line.room.get("rest")
            if world_cpus:
                docker_cli.docker("update", "--cpuset-cpus", keeper_placing.text(world_cpus), self.world,
                                  check=False, timeout=STEP_S)
            if self.realtime is not None:
                robot_args = line.cpus(ROBOT)
                if robot_args:
                    docker_cli.docker("update", *robot_args, self.robot_container, check=False, timeout=STEP_S)
        except (OSError, subprocess.SubprocessError):
            pass

    def play(self, case_path: str | Path, seed: int, player: Solver | str, out_dir: Path, *,
             run: dict | None = None,
             limit_s: float | None = None, time_scale: float | None = None, use_keeper: bool = True,
             _line: keeper.TrialLine | None = None) -> dict:
        """Run one lone trial on this standing slot and return the classified record.

        If `warm()` already pre-booted the matching `(case_path, seed, player_kind)` at `RTB_HOLD`, trial startup
        claims the pre-warmed slot immediately (~0.02 s for house, ~0.6 s for boxed solvers).
        """
        if isinstance(self._state, _SlotClosed):
            raise refused("StandingSlot", "play", self._state)
        level = P.house_level(player)
        if level is None:
            player.check()
        named = CaseArg.of(case_path)
        case = case_for(load_case(named.source), self.robot).with_limit(limit_s, time_scale=time_scale).timed()
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        P.write_trial(out_dir, case, seed, {"robot": self.robot}, {"robot": player}, self.camera, run)
        if (na := na_result(case, self.robot, seed, sealed=True)) is not None:
            return P.not_run(player, na, out_dir)

        want = WarmSpec(
            case_ref=named.host_ref(),
            seed=seed,
            player_kind=f"house:{level}" if level is not None else "solver",
            camera=self.camera,
            limit_s=limit_s, time_scale=time_scale,
        )
        t_claim = time.perf_counter()
        trial_tag = _line.trial if _line else uuid.uuid4().hex[:8]
        line: keeper.TrialLine | None = _line
        owns_line = _line is None
        started = False

        box_name: str | None = None
        cutter_name: str | None = None
        lent = login.Lent("", {})
        given_back: list[str] | None = None
        saved = False
        mine = solver_folder(out_dir)
        feedback = evidence.completion(None)

        try:
            if use_keeper and line is None:
                ask = _slot_ask(case, self.robot, player, self.camera, self.device)
                line = keeper.TrialLine(trial_tag, ask)
            self._apply_keeper_cpus(line, up=False)
            if owns_line and line is not None:
                line.boot()
            # Fetch the parked future by name, then verify its content before releasing HOLD.
            inputs = named.content_digest(robot=self.robot)
            warm_hit = (isinstance(self._state, _SlotWarmed) and self._state.spec == want
                        and self._state.inputs == inputs)
            if warm_hit and self._shared_renderer:
                # A parked camera retains its original connection. Rejoin a replacement before releasing HOLD.
                warm_hit = renderer.ensure(self.device).stat().st_ctime_ns == self._socket_created_ns
            if not warm_hit:
                self.warm(case_path, seed, player_is_house=level is not None,
                          house_level=level or "reference", limit_s=limit_s, time_scale=time_scale, out_dir=out_dir)

            with self._lock:
                if not isinstance(self._state, _SlotWarmed):
                    raise refused("StandingSlot", "play", self._state)
                if self._state.inputs != inputs or self._state.spec != want:
                    raise RuntimeError("standing episode inputs changed during boot")
                boot_s = self._state.boot_s
                self._to(_SlotPlaying(tag=self._state.tag, boot_s=boot_s))
                # 1. Start fresh solver box (only container created per trial)
                task_text = ""
                if level is None:
                    box.command_of(player)
                    task_text = first_task(case, player.box_share, self.way_out)
                    mine.mkdir(parents=True, exist_ok=True)
                    (mine / "prompt.txt").write_text(task_text, encoding="utf-8")
                    box_name, cutter_name, lent = self._start_box(trial_tag, player, line=line)

                # 2. Release HOLD (realtime) or send hello (stepped) -> world starts clock at t = 0.0
                if self.realtime is not None:
                    (self.out / AGENT_SET).write_text("1\n", encoding="ascii")
                    deadline = time.monotonic() + 30.0
                    while not ready_file(self.out).exists():
                        self._check_start(out_dir)
                        if time.monotonic() > deadline:
                            raise TimeoutError("standing world did not emit ready after releasing hold")
                        stopping.sleep(0.01)
                elif level is None:
                    docker_cli.docker("exec", self.world, T.WORLD_PYTHON, "-c", T.HELLO, timeout=30.0)

                if line is not None:
                    line.up(slot=self.id)
                    self._apply_keeper_cpus(line, up=True)
                start_s = round(time.perf_counter() - t_claim, 3)

                # 3. Run solver (or let house play)
                started = True
                res_path = result_file(self.out)
                played = None
                if level is None:
                    ended = threading.Event()

                    def _watch_over() -> None:
                        while not ended.is_set():
                            try:
                                if res_path.exists() or _rpc(self.sock_path, {"op": "status"}, timeout_s=5.0).get("done"):
                                    ended.set()
                                    P.world_ended(res_path)
                                    return
                            except OSError:
                                ended.set()
                                return
                            time.sleep(0.2)

                    watcher = threading.Thread(target=copy_context().run, args=(_watch_over,), daemon=True)
                    watcher.start()
                    t0 = time.perf_counter()
                    try:
                        with live_transcript(mine):
                            ran = box.run(player, task_text, box_name, case.limit() + P.SOLVER_MARGIN_S, ended, lent)
                        played = (ran, None, round(time.perf_counter() - t0, 2))
                    except Exception as exc:
                        played = (None, exc, round(time.perf_counter() - t0, 2))
                    finally:
                        ended.set()
                        watcher.join(timeout=2.0)

                # 4. Wait for world result
                st_end = _wait_for_world(self.sock_path, res_path,
                                         T.FIRST_REQUEST_TIMEOUT_S + case.limit() + case.claim_window_s + 30)
                result = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
                P.world_ended(result)
                ended_info: Stopped | None = (None if result is not None
                                              else Stopped.of(self.out, st_end.get("exit"), False))

                # 5. Collect logs, /work, cut verdict, compute samples, and logins before stopping box & soft-resetting
                if result is not None and cutter_name is not None:
                    delay, cut_void = self._judge_cut(out_dir, cutter_name)
                    result["cut_delay_s"] = delay
                    if cut_void is not None and "void" not in result:
                        result["void"] = cut_void
                if box_name is not None:
                    box.end_programs(box_name)
                    given_back = login.give_back(lent)
                    try:
                        keep_work_bounded(
                            box_name, mine, work_dir=T.WORK,
                            max_bytes=T.WORK_KEEP_BYTES, timeout_s=T.WORK_KEEP_S,
                        )
                    except (OSError, subprocess.SubprocessError):
                        pass

                proxy_text = self._slice_proxy_log(mine / "proxy.log") if level is None else ""
                self._copy_out(out_dir)

                if result is not None and box_name is not None:
                    ready = ready_file(out_dir)
                    zero_s = ready.stat().st_mtime if ready.exists() else None
                    compute, killed = gate.compute(record.machine(out_dir), zero_s)
                    result["compute"] = compute
                    if killed is not None and "void" not in result:
                        result["void"] = killed

                # Read the active slot while its lock is held. A previous occupant's output folder is never input.
                gate_word = evidence.what(self._state.tag, [self.out]) if self.realtime is not None else None
                feedback = evidence.completion(result, gate_word)

                # A published result can precede the world's exit. Only join an outstanding episode.
                if not st_end.get("done"):
                    _stop_world(self.sock_path)
                tag_to_clean = self._current_tag
                self._current_tag = None
                self._box_cgroup = None
                if tag_to_clean:
                    shutil.rmtree(self.machine / tag_to_clean, ignore_errors=True)
                self._to(_SlotIdle())

                # 7. Assemble classified record
                slot_meta = {"id": self.id, "warm_hit": warm_hit, "start_s": start_s, "boot_s": boot_s}
                if level is not None:
                    record_out = {
                        "config": P._config(level), "player": P.player_name(level), "case": case.id,
                        "robot": self.robot, "seed": seed, "network": None, "limit_s": case.limit(),
                        "camera": self.camera, "link": asdict(self.link) if self.link else None,
                        "problems": [], "notes": [], "slot": slot_meta,
                    }
                    P.keep_ending(record_out, ended_info)
                    classify(record_out, result, None, house=True)
                    return P._save(record_out, out_dir)
                else:
                    record_out = {
                        "config": asdict(player), "player": player.name, "case": case.id, "robot": self.robot,
                        "seed": seed, "network": self.way_out.name, "way_out": self.way_out.block(),
                        "limit_s": case.limit(), "solver_version": box.version(player),
                        "share": player.box_share.block(), "camera": self.camera,
                        "link": asdict(self.link) if self.link else None, "problems": [], "notes": [],
                        "slot": slot_meta, **({"unsealed": True} if player.unsealed else {}),
                    }
                    if player.unsealed:
                        record_out["notes"].append(f"unsealed --dev trial: {player.mount} mounted read-only at /opt/solver")
                    P._kept(played, record_out, mine)
                    P.keep_ending(record_out, ended_info)
                    record_out["notes"].extend(given_back or ())
                    classify(record_out, result, P.read(mine / "transcript.jsonl"), proxy_text)
                    archived = P._save(record_out, out_dir, scrub.words(player.secrets, [lent]))
                    saved = True
                    return archived
        except MachineUnready as error:
            if started:
                raise
            return P._not_started(player, case, self.robot, seed, out_dir, P.NotStarted.of(error))
        finally:
            if level is None and not saved:
                # Even interrupted folders are archived. Recover refreshed credentials before redacting files.
                if box_name and given_back is None:
                    with suppress(OSError, RuntimeError, subprocess.SubprocessError):
                        box.end_programs(box_name)
                    with suppress(OSError, RuntimeError, subprocess.SubprocessError):
                        login.give_back(lent)
                P._scrubbed_anyway(out_dir, player.secrets, [lent])
            self._box_cgroup = None
            with self._lock:
                if isinstance(self._state, _SlotPlaying):
                    self._current_tag = None
                    self._to(_SlotIdle())
            if line is not None:
                with suppress(OSError, NoAnswer, RuntimeError):
                    line.ended(*feedback)
            try:
                for cname in (cutter_name, box_name):
                    if cname:
                        docker_cli.docker("rm", "-f", cname, check=False, timeout=STEP_S)
            finally:
                if owns_line:
                    _release(line)

    def close(self) -> None:
        with self._lock:
            if isinstance(self._state, _SlotClosed):
                return
            self._to(_SlotClosed())
        atexit.unregister(self._atexit_fn)
        self._monitor_stop.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=3.0)
        if self.sock_path.exists():
            try:
                _rpc(self.sock_path, {"op": "shutdown"}, timeout_s=10.0)
            except OSError:
                pass
        for cname in (self.robot_container, self.world, self.proxy):
            docker_cli.docker("rm", "-f", cname, check=False, timeout=STEP_S)
        for vname in (self.cam_volume, self.rt_volume, self.box_volume):
            docker_cli.docker("volume", "rm", "-f", vname, check=False, timeout=STEP_S)
        docker_cli.docker("network", "rm", self.network, check=False, timeout=STEP_S)
        _remove_tree_any(self.root)


class SlotPool:
    """Thread-safe pool of `StandingSlot`s with asynchronous standby pre-warming and bounded LRU idle eviction."""

    def __init__(self, *, max_standby: int = 2, max_idle: int | None = None):
        self._lock = threading.Lock()
        self._idle: list[StandingSlot] = []
        self._all: list[StandingSlot] = []
        self._warming: dict[WarmSpec, tuple[StandingSlot, Future]] = {}
        self._max_standby = max(1, int(max_standby))
        self._max_idle = max(1, int(max_idle)) if max_idle is not None else max(2, self._max_standby)
        self._pool = ThreadPoolExecutor(max_workers=self._max_standby, thread_name_prefix="rtb-slot-warm")
        self._closed = False

    def warm_robots(self) -> set[str]:
        """Robots that currently have a warm idle or warming standing slot in this pool."""
        with self._lock:
            robots = {s.robot for s in self._idle if not isinstance(s._state, (_SlotMade, _SlotClosed))}
            robots |= {s.robot for s, _ in self._warming.values()}
            return robots

    def _slot_matches(self, slot: StandingSlot, robot: str, way_out: WayOut, camera: bool,
                      options: dict | None = None, place_gpu: bool = False, device: str | None = None) -> bool:
        return ((device is None or slot.device == device) and slot.robot == robot and slot.way_out == way_out
                and slot.camera == camera and slot.place_gpu == bool(place_gpu) and slot.options == dict(options or {}) and slot.healthy())

    def prewarm(self, case_path: str | Path, robot: str, seed: int, *, way_out: WayOut = WayOut(),
                camera: bool | None = None, player_is_house: bool = False, house_level: str = "reference",
                limit_s: float | None = None,
                time_scale: float | None = None, idle_only: bool = False) -> Future | None:
        """Asynchronously pre-boot an idle (or new, unless `idle_only=True`) standing slot for
        `(case_path, robot, seed)` to `RTB_HOLD`."""
        named = CaseArg.of(case_path)
        loaded = case_for(load_case(named.source), robot)
        cam = has_camera(loaded, sealed=True) if camera is None else bool(camera)
        place_gpu = cam and T.is_place_world(loaded)
        opts = dict(loaded.robot.options)
        spec = WarmSpec(
            case_ref=named.host_ref(), seed=seed,
            player_kind=f"house:{house_level}" if player_is_house else "solver",
            camera=cam, limit_s=limit_s, time_scale=time_scale,
        )
        with self._lock:
            if self._closed or spec in self._warming:
                return None
            slot = next((s for s in self._idle if self._slot_matches(s, robot, way_out, cam, opts, place_gpu)), None)
            if slot is not None:
                self._idle.remove(slot)
            elif idle_only:
                return None
            else:
                slot = StandingSlot(robot, way_out=way_out, camera=cam, options=opts, place_gpu=place_gpu)
                self._all.append(slot)
            fut = self._pool.submit(self._do_warm, slot, case_path, seed, player_is_house, house_level,
                                    limit_s, time_scale)
            self._warming[spec] = (slot, fut)
            return fut

    def _do_warm(self, slot: StandingSlot, case_path, seed, player_is_house, house_level, limit_s, time_scale) -> float:
        slot.start()
        if slot.realtime is None and player_is_house:
            # Stepped house episodes begin running immediately upon start; keep warm world container ready instead.
            return 0.0
        return slot.warm(case_path, seed, player_is_house=player_is_house, house_level=house_level,
                         limit_s=limit_s, time_scale=time_scale)

    def acquire(self, case_path: str | Path, robot: str, seed: int, *, way_out: WayOut = WayOut(),
                camera: bool | None = None, player_is_house: bool = False, house_level: str = "reference",
                limit_s: float | None = None,
                time_scale: float | None = None, device: str | None = None) -> StandingSlot:
        named = CaseArg.of(case_path)
        loaded = case_for(load_case(named.source), robot)
        cam = has_camera(loaded, sealed=True) if camera is None else bool(camera)
        place_gpu = cam and T.is_place_world(loaded)
        opts = dict(loaded.robot.options)
        spec = WarmSpec(
            case_ref=named.host_ref(), seed=seed,
            player_kind=f"house:{house_level}" if player_is_house else "solver",
            camera=cam, limit_s=limit_s, time_scale=time_scale,
        )
        waiting: tuple[StandingSlot, Future] | None = None
        with self._lock:
            waiting = self._warming.pop(spec, None)
        if waiting is not None:
            slot, fut = waiting
            try:
                fut.result()
                if self._slot_matches(slot, robot, way_out, cam, opts, place_gpu, device):
                    return slot
            except Exception:
                pass  # discard the failed prewarm and run the ordinary startup below
            with self._lock:
                if slot in self._all:
                    self._all.remove(slot)
            slot.close()
        evict: StandingSlot | None = None
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot acquire from a closed pool")
            for idx, s in enumerate(self._idle):
                if s.warmed_spec == spec and self._slot_matches(s, robot, way_out, cam, opts, place_gpu, device):
                    return self._idle.pop(idx)
            for idx, s in enumerate(self._idle):
                if self._slot_matches(s, robot, way_out, cam, opts, place_gpu, device):
                    return self._idle.pop(idx)
            # Evict the oldest mismatched idle slot when switching robot/world signatures so idle slots stay bounded
            if self._idle and len(self._idle) >= self._max_idle:
                evict = self._idle.pop(0)
                if evict in self._all:
                    self._all.remove(evict)
            slot = StandingSlot(robot, way_out=way_out, camera=cam, options=opts, place_gpu=place_gpu, device=device)
            self._all.append(slot)
        if evict is not None:
            evict.close()
        slot.start()
        return slot

    def release(self, slot: StandingSlot) -> None:
        is_healthy = slot.healthy()
        evict: list[StandingSlot] = []
        with self._lock:
            if self._closed or not is_healthy:
                if slot in self._all:
                    self._all.remove(slot)
                evict.append(slot)
            else:
                self._idle.append(slot)
                while len(self._idle) > self._max_idle:
                    old = self._idle.pop(0)
                    if old in self._all:
                        self._all.remove(old)
                    evict.append(old)
        for old in evict:
            old.close()

    def play(self, case_path: str | Path, robot: str, seed: int, player: Solver | str, out_dir: Path, *,
             camera: bool | None = None, run: dict | None = None,
             limit_s: float | None = None, time_scale: float | None = None,
             use_keeper: bool = True) -> dict:
        stopping.sleep(0.0)
        level = P.house_level(player)
        if level is None:
            player.check()
        named = CaseArg.of(case_path)
        case = case_for(load_case(named.source), robot).with_limit(limit_s, time_scale=time_scale).timed()
        out_dir = Path(out_dir).resolve()
        cam = has_camera(case, sealed=True) if camera is None else bool(camera)
        if (na := na_result(case, robot, seed, sealed=True)) is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            P.write_trial(out_dir, case, seed, {"robot": robot}, {"robot": player}, cam, run)
            return P.not_run(player, na, out_dir)

        way_out = WayOut(internet=False) if level is not None else player.way_out
        line = None
        slot: StandingSlot | None = None
        try:
            if use_keeper:
                line = keeper.TrialLine(uuid.uuid4().hex[:8], _slot_ask(case, robot, player, cam))
                line.boot()
            slot = self.acquire(case_path, robot, seed, way_out=way_out, camera=cam,
                                device=line.device if line else None, player_is_house=level is not None,
                                house_level=level or "reference", limit_s=limit_s, time_scale=time_scale)
            return slot.play(case_path, seed, player, out_dir, run=run, limit_s=limit_s, time_scale=time_scale,
                             use_keeper=use_keeper, _line=line)
        except MachineUnready as error:
            if slot is not None:  # slot.play owns the boundary between startup and an active solver
                raise
            out_dir.mkdir(parents=True, exist_ok=True)
            P.write_trial(out_dir, case, seed, {"robot": robot}, {"robot": player}, cam, run)
            return P._not_started(player, case, robot, seed, out_dir, P.NotStarted.of(error))
        finally:
            try:
                if slot is not None:
                    self.release(slot)
            finally:
                _release(line)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            warming = list(self._warming.values())
            self._warming.clear()
            slots = list(self._all)
            self._all.clear()
            self._idle.clear()
        for _, fut in warming:
            try:
                fut.result(timeout=30.0)
            except Exception:
                pass
        self._pool.shutdown(wait=False)
        for slot in slots:
            slot.close()
