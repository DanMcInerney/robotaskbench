"""The seal's own verdict on a real-time episode (rtb/trial/trial.py's `result`), with Docker a recorder and the run's folder
written as the world and the cutter write it, so no container runs (F5, F20):
- the cut's delay, from the world's mark to the cutter's, both on the machine's boot clock, is in the result and
  `cut.json`; past CUT_WAIT_S, or with no word from the cutter, the episode is void (`cut_missed`) and its record invalid;
- the result waits for a look at the disk begun after it, so a write at the episode's end is judged: the agent past its
  cap is the solver's failure, scored (`disk_cap`), and so is the robot past its own on a robot with a login, but void on
  one without; so is one with more files than Docker can count in a look's time; Docker's own disk short with no
  container past its cap is the machine's, void (`host_disk_short`);
- the agent's container has the solver's compute budget (`Share`), which its trial asks the keeper for (F2);
- a look is the keeper's, asked for the robot's container and the agent's together, and a slow one makes the watch wait
  the longer for the next (`DISK_LOOK_SHARE`), its time in the result (`disk_look_s`);
- a watch that failed raises, and so does a result with no cut where the wire should have been cut;
- the cutter takes down the agent's interface on the robot's network, the one with the hardware address Docker gave it
  there, and the seal refuses to start one when not exactly one interface has it (F4).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rtb.core.ending import BootFailed, Telling, telling
from rtb.box.network import WayOut
from rtb.core.world import REPO
from keeper_standin import KeeperHere

from rtb.hosts import docker_cli
from rtb.box.share import Share
from rtb.hosts.realtime.asks import DISK_CAP
from rtb.keeper import client
from rtb.keeper.wire import TRIAL
from rtb.trial import trial as seal
from rtb.trial import watch as watching
from rtb.trial.classify import classify

# every test here has a keeper in its own process, in the machine's place (tests/keeper_standin.py)
pytestmark = [pytest.mark.contract, pytest.mark.usefixtures("keeper_here")]


@pytest.fixture(autouse=True)
def no_box_is_equipped(monkeypatch):
    """Nothing here has a Docker to put `rtb-task` and `/work` into a box with (`Trial._equip`)."""
    monkeypatch.setattr(seal.Trial, "_equip", lambda self, box: None)

CASE = REPO / "tests" / "fixtures" / "w01.yaml"
ROBOT, AGENT, WORLD = "rtb-robot-test", "rtb-agent-test", "rtb-world-test"


class _Docker:
    """The machine's side of the watch. Docker's commands, each kept with when it came (`killed`). And the keeper's
    look at the episode's disk (`look`, in rtb/keeper/disk.py's place): each container's own writes (`sizes`, by
    name), what's free on Docker's disk (`free`, bytes), every look kept with when it came, a look taking `look_s`,
    one that fails when `broken`, and containers whose files Docker can't count in its time (`uncountable`: with the
    world's among them, the fault is Docker's, and the look fails)."""

    def __init__(self, look_s: float = 0.0):
        self.sizes, self.look_s, self.broken, self.calls = {ROBOT: 10, AGENT: 10}, look_s, False, []
        self.free = 500 * 2**30
        self.uncountable: set[str] = set()
        self.seen: list[tuple[float, tuple[str, ...]]] = []

    def __call__(self, *args, check=True, stderr=False, timeout=None):
        self.calls.append((time.monotonic(), args))
        return ""

    def look(self, trial: str, names: list[str]) -> dict:
        came = time.monotonic()
        try:  # kept once answered: a test that waits for a look and then writes mustn't change the look it saw
            if self.broken:
                raise OSError("Docker went away")
            if WORLD in self.uncountable:
                raise RuntimeError("it counted no container's writes in a look's time, the world's among them")
            time.sleep(self.look_s)
            return {"began": came, "took": time.monotonic() - came, "free": self.free,
                    "sizes": {n: self.sizes[n] for n in names if n in self.sizes and n not in self.uncountable},
                    "uncounted": [n for n in names if n in self.uncountable]}
        finally:
            self.seen.append((came, tuple(names)))

    def looks(self) -> list:
        return list(self.seen)

    def killed(self) -> list:
        return [args[1] for _, args in self.calls if args[0] == "kill"]


def _watched(episode: seal.Trial, docker: _Docker) -> None:
    """The episode's trial on the test's keeper, as `__enter__` leaves it, whose looks at its disk `docker` answers.
    A test's episodes come one after another: the one before this has left, and its room goes with it."""
    keeper = KeeperHere.active
    for earlier in getattr(keeper, "lines", ()):
        earlier.close()
    keeper.disk = docker.look
    episode.line = client.TrialLine(episode.tag, episode.ask())
    keeper.lines = [episode.line]


def _episode(tmp_path: Path, monkeypatch, docker: _Docker, *, cut_s: float | None = None,
             cut_done_s: float | None = None, how: str = "down", login: str | None = None,
             drive_free: int | None = None) -> seal.Trial:
    """A real-time episode as the seal holds it once the world has written its result: LeKiwi's (with a `login` when
    given, which it hasn't), its robot's container and its agent's watched, the world's mark of the cut and the cutter's,
    on the boot clock, when given, and on Windows what's free on the drive Docker Desktop's disk grows on."""
    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(docker_cli, "desktop_drive_free", lambda: drive_free)
    episode = seal.Trial(CASE, 0, tmp_path, robot="lekiwi", way_out=WayOut(internet=False), camera=False)
    episode.boxes["robot"] = AGENT
    assert episode.realtime is not None and episode.realtime.login is None
    if login is not None:
        episode.computers["robot"] = replace(episode.realtime, login=login)
    episode.out_dir.mkdir(parents=True, exist_ok=True)
    episode.up = seal.Booted(SimpleNamespace(robot_name=ROBOT, robot_names={"robot": ROBOT}, world_name=WORLD,
                                             tag="0b0b0b0b"), {"robot": "10.0.0.7"})
    episode._making(seal.Made.BOX, AGENT)
    _watched(episode, docker)
    (tmp_path / "world").mkdir(exist_ok=True)
    (tmp_path / "world" / "result.json").write_text(json.dumps({"success": False, "client_connected": True}),
                                                    encoding="utf-8")
    if cut_s is not None:
        (tmp_path / "cut").write_text(f"{cut_s:.3f}\n", encoding="ascii")
    if cut_done_s is not None:
        (tmp_path / seal.CUT_DONE).write_text(f"{cut_done_s:.2f} {how}\n", encoding="ascii")  # as `CUTTER` writes it
    episode._watch.start()
    episode.life.state = seal.L.Running()  # as `__enter__` leaves it
    return episode


def test_a_boot_tried_again_forgets_what_the_failed_boots_watch_found(tmp_path, monkeypatch):
    """Else the next boot's watch ends at once, no cap applies, and a solver is started and paid for on a run already void."""
    docker = _Docker()
    docker.free = 2**30
    episode = _episode(tmp_path, monkeypatch, docker, cut_s=1000.0, cut_done_s=1000.04)
    deadline = time.monotonic() + 10.0
    while episode._watch.void is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert episode._watch.void["failure"] == "host_disk_short", episode._watch.void
    episode._stop_watching()
    docker.free = 500 * 2**30  # the next boot's: room on the disk
    episode._watch.start()
    result = _judged(episode)
    assert "void" not in result and result["scored"] == [] and result["disk_look_s"] is not None, result


def test_a_failed_boots_watch_that_wont_end_stops_the_episode(tmp_path, monkeypatch):
    """It would go on looking at the seal's containers, the next boot's, and stopping them past their caps, outside the
    next boot's verdict."""
    looking, leave = threading.Event(), threading.Event()

    class Stuck(_Docker):
        def look(self, trial, names):
            looking.set()
            leave.wait(10.0)
            return super().look(trial, names)

    episode = _episode(tmp_path, monkeypatch, Stuck())
    stuck = episode._watch
    assert looking.wait(10.0)
    monkeypatch.setattr(watching, "LAST_LOOK_S", 0.01)
    try:
        with pytest.raises(RuntimeError, match="hadn't ended"):
            episode._stop_watching()
        assert episode._watch is stuck  # no next boot's watch beside it
    finally:
        leave.set()
        stuck._thread.join(10.0)


def test_a_proxy_that_failed_its_fence_is_not_kept_for_the_next_boot(tmp_path, monkeypatch):
    """A boot tried again keeps the way out's proxy only once it's up and fenced: `home`'s agent must have no unfenced one."""
    docker = _Docker()
    monkeypatch.setattr(docker_cli, "docker", docker)
    episode = seal.Trial(CASE, 0, tmp_path, robot="lekiwi", way_out=WayOut())
    _watched(episode, docker)
    assert episode.way_out.proxied and not episode.proxied

    def no_fence(name: str) -> None:
        raise subprocess.CalledProcessError(1, "docker")

    monkeypatch.setattr(episode, "_fence", no_fence)
    with pytest.raises(subprocess.CalledProcessError):
        episode._start_proxy("robot")
    assert not episode.proxied
    monkeypatch.setattr(episode, "_fence", lambda name: None)
    episode._start_proxy("robot")
    assert episode.proxied


def world_fails_to_boot(out: Path) -> None:
    """What a world whose robot doesn't boot leaves in its folder, by its own writer (rtb/core/ending.py)."""
    with contextlib.suppress(BootFailed), telling(out):
        raise BootFailed("gap_missed")


class _Daemon:
    """Docker as it treats what an episode makes, as probed on Docker 29.6.2 (23 November 2026): `docker run -d` makes its
    container even when its start then fails (exit 127, the container left `created`), and refuses a name in use (125);
    `docker rm -f` removes, and a name with no container is nothing; a network with a container on it is not removed ("has
    active endpoints"), and one is not made under a name in use ("already exists"). The world is a stand-in: once run, it
    is ready, or (`boots_failing`) its first `boots_failing` worlds end at once by `BootFailed`, each saying so in its
    folder by its own writer; a real-time one holds its ready line until the seal's `AGENT_SET`. A command for which `fails(args)` is true fails, after making what it makes."""

    def __init__(self, out: Path, fails=lambda args: False, boots_failing: int = 0):
        self.out, self.fails, self.boots_failing = out, fails, boots_failing
        self.containers: dict[str, set[str]] = {}  # each container, and the networks it is on
        self.networks: set[str] = set()
        self.volumes: set[str] = set()
        self.worlds: list[str] = []
        self.trial: dict[str, str] = {}  # whose each thing is, by its trial's label
        self.unlabelled: list[str] = []  # what was made with no trial's label: nothing would remove it
        if KeeperHere.active is not None:  # what the test's keeper is asked to remove goes from here
            KeeperHere.active.docker = self

    def _made(self, name: str, args: tuple) -> None:
        whose = next((b.partition("=")[2] for a, b in zip(args, args[1:])
                      if a == "--label" and b.startswith(f"{TRIAL}=")), None)
        if whose is None:
            self.unlabelled.append(name)
        else:
            self.trial[name] = whose

    def may_remove(self, names: list[str]) -> bool:
        """Whether Docker removes these containers when the keeper asks (`_Refusing` refuses some)."""
        return True

    def keeper_removes(self, trial: str, only: list[str] | None) -> tuple[list[str], list[str]]:
        """What the keeper's removal of `trial`'s things comes to (rtb/keeper/cleaning.py): those that carry its
        label, or `only` those of them with these names; the containers, then the volumes, then the networks, one
        with a container still on it refused. What was removed, and what could not be, each with why."""
        mine = [name for name, whose in self.trial.items() if whose == trial and (only is None or name in only)]
        removed, left = [], []
        containers = [name for name in mine if name in self.containers]
        if containers and not self.may_remove(containers):
            left += [f"{name}: cannot remove container: did not receive an exit event" for name in containers]
        else:
            for name in containers:
                del self.containers[name]
                removed.append(name)
        for name in mine:
            if name in self.volumes:
                self.volumes.discard(name)
                removed.append(name)
            elif name in self.networks:
                if any(name in nets for nets in self.containers.values()):
                    left.append(f"{name}: network {name} has active endpoints")
                else:
                    self.networks.discard(name)
                    removed.append(name)
        for name in removed:
            self.trial.pop(name, None)
        return removed, left

    def refuse(self, args: tuple, code: int, why: str, check: bool) -> str:
        if check:
            raise subprocess.CalledProcessError(code, ["docker", *args], output="", stderr=why)
        return ""

    def failed_boot(self, world: str) -> bool:
        return world in self.worlds[:self.boots_failing]

    def __call__(self, *args, check=True, stderr=False, timeout=None):
        if args[:3] == ("run", "-d", "--name"):
            name = args[3]
            if name in self.containers:
                return self.refuse(args, 125, f'Conflict. The container name "/{name}" is already in use', check)
            nets = {args[i + 1] for i, a in enumerate(args) if a == "--network"} - {"none"}
            self.containers[name] = {n for n in nets if not n.startswith("container:")}
            self._made(name, args)
            if world := name.startswith("rtb-world-"):
                self.worlds.append(name)
            if self.fails(args):
                return self.refuse(args, 127, "OCI runtime create failed", check)
            if world:
                self.start_world(name, args)
            return "f" * 64
        if self.fails(args):
            return self.refuse(args, 1, "it failed", check)
        if args[:2] == ("rm", "-f"):
            for name in args[2:]:
                self.containers.pop(name, None)
            return ""
        if args[:2] == ("network", "create"):
            if args[-1] in self.networks:
                return self.refuse(args, 1, f"network with name {args[-1]} already exists", check)
            self.networks.add(args[-1])
            self._made(args[-1], args)
            return ""
        if args[:2] == ("network", "rm"):
            if any(args[2] in nets for nets in self.containers.values()):
                return self.refuse(args, 1, f"network {args[2]} has active endpoints", check)
            self.networks.discard(args[2])
            return ""
        if args[:2] == ("network", "connect"):
            self.containers[args[-1]].add(args[-2])
            return ""
        if args[:2] == ("volume", "create"):
            self.volumes.add(args[-1])
            self._made(args[-1], args)
            return ""
        if args[:2] == ("volume", "rm"):
            self.volumes.discard(args[-1])
            return ""
        if args[0] == "inspect" and "{{.State." in args[2]:
            if args[3] not in self.containers:
                return self.refuse(args, 1, f"no such object: {args[3]}", check)
            said = args[2]
            for field, value in zip(("Running", "ExitCode", "OOMKilled"), self.state(args[3])):
                said = said.replace("{{.State.%s}}" % field, str(value).lower())
            return said
        if args[0] == "logs":
            return self.log(args[1])
        if args[0] == "inspect" and "IPAddress" in args[2]:
            return "10.0.0.7"
        if args[0] == "inspect" and "MacAddress" in args[2]:
            return "02:42:0a:00:00:07"
        if args[0] == "exec" and "grep" in " ".join(args):
            return f"{seal.NET_DEVICES}/eth0/address"
        if args[0] == "exec" and args[2:] == ("cat", "/etc/resolv.conf"):
            return "nameserver 127.0.0.11\n# ExtServers: [1.1.1.1]\n"
        return ""

    def start_world(self, name: str, args: tuple) -> None:
        if self.failed_boot(name):
            world_fails_to_boot(self.out)
        elif "--network" in args and args[args.index("--network") + 1] == "none":  # a real-time one
            threading.Thread(target=self._world, daemon=True).start()
        else:
            Telling(self.out).ready({"ready": "tcp://0.0.0.0:7555"})

    def state(self, name: str) -> tuple[bool, int, bool]:
        """Whether the container runs, its exit code, and whether the kernel killed a process of it for memory."""
        return (False, 2, False) if self.failed_boot(name) else (True, 0, False)

    def log(self, name: str) -> str:
        return ""

    def _world(self) -> None:
        from rtb.hosts.realtime import AGENT_SET

        deadline = time.monotonic() + 20
        while not (self.out / AGENT_SET).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        Telling(self.out).ready({"ready": seal.REALTIME_ENDPOINT})

    def left(self) -> dict:
        return {kind: things for kind, things in (("containers", sorted(self.containers)),
                                                   ("networks", sorted(self.networks)),
                                                   ("volumes", sorted(self.volumes))) if things}


def _real_time_room(monkeypatch) -> None:
    """A Linux host for a stack whose Docker is a recorder. Its room is the test's keeper's (`keeper_here`), which
    has room at once for a stack on its made-up machine."""
    from rtb.trial import stack as container

    monkeypatch.setattr(container, "_windows", lambda: False)


class _Refusing(_Daemon):
    """Docker that refuses to remove the containers for which `refuses(("rm", "-f", *names))` is true, as it does a
    container whose exit it never heard of ("did not receive an exit event"), and removes nothing of them. Every
    command asked is in `said`."""

    def __init__(self, out: Path, refuses, **kw):
        super().__init__(out, **kw)
        self.refuses, self.said = refuses, []

    def __call__(self, *args, check=True, stderr=False, timeout=None):
        self.said.append(args)
        return super().__call__(*args, check=check, stderr=stderr, timeout=timeout)

    def may_remove(self, names: list[str]) -> bool:
        return not self.refuses(("rm", "-f", *names))


def test_a_world_made_but_not_started_is_removed_with_the_trial(tmp_path, monkeypatch):
    """Off the real-time host, the world's container is made and its start fails: the trial isn't started, and the
    container goes with the rest of it, as Docker leaves a container whose start failed made."""
    out = tmp_path / "run"
    docker = _Daemon(out, fails=lambda args: args[:3] == ("run", "-d", "--name") and args[3].startswith("rtb-world-"))
    monkeypatch.setattr(docker_cli, "docker", docker)
    with pytest.raises(subprocess.CalledProcessError, match="127"):
        seal.Trial(CASE, 0, out, robot="crazyflie", way_out=WayOut(internet=False), camera=False).__enter__()
    assert docker.left() == {} and KeeperHere.active.trials == {}, docker.left()


def test_what_the_machine_failed_in_a_trials_setup_stays_a_void_by_its_type(tmp_path, monkeypatch):
    """The machine gives no answer as the trial sets a box up beside a robot that boots: the trial isn't started for
    that reason, by its type, so its runner makes it a void, and nothing of it is left. Any error there used to
    become a plain one, which is none."""
    from rtb.hosts.room import NoAnswer

    def silent(self, side):
        raise NoAnswer("the machine's keeper didn't answer for the solver's box")

    docker = _Daemon(tmp_path / "run")
    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.0)
    monkeypatch.setattr(seal.Trial, "_start_box", silent)
    _real_time_room(monkeypatch)
    with pytest.raises(NoAnswer, match="didn't answer for the solver's box"):
        seal.Trial(REPO / "cases" / "h1-go.yaml", 0, tmp_path / "run", robot="turtlebot3",
                   way_out=WayOut(internet=False), camera=False).__enter__()
    assert len(docker.worlds) == 1 and docker.left() == {}, docker.left()


def test_a_failed_boots_containers_that_docker_would_not_remove_are_removed_with_the_trial(tmp_path, monkeypatch):
    """The first boot ends by `BootFailed` and Docker refuses to remove its box and cutter: they are still the
    trial's, so its teardown names them again, and nothing is left. On the first take of the old seal the failed
    boot's teardown forgot them whether or not Docker had removed them, and the cutter was left."""
    out = tmp_path / "run"
    docker = _Refusing(out, lambda args: len(docker.worlds) == 1 and any(("-agent-" in a or "-cut-" in a)
                                                                        for a in args[2:]), boots_failing=1)
    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.6)
    _real_time_room(monkeypatch)
    trial = seal.Trial(REPO / "cases" / "h1-go.yaml", 0, out, robot="turtlebot3", way_out=WayOut(), camera=False)
    with pytest.raises(RuntimeError, match="is already in use"):  # the next boot's box: its name is still taken
        trial.__enter__()
    assert len(docker.worlds) == 2 and docker.left() == {}, docker.left()


@pytest.mark.parametrize("fails", ["room", "network"])
def test_a_real_time_episode_whose_stack_never_started_keeps_no_world_log(tmp_path, monkeypatch, fails):
    """The episode's trial is given no room, or its network can't be made, so no world container was made: the run's
    folder has no `world.log` (one would hold only Docker's "No such container"). On the branch's first take the stack
    kept none but the seal's own teardown wrote one."""
    out = tmp_path / "run"
    docker = _Daemon(out, fails=lambda args: fails == "network" and args[:2] == ("network", "create"))
    monkeypatch.setattr(docker_cli, "docker", docker)
    _real_time_room(monkeypatch)
    if fails == "room":
        def no_room(*a, **k):
            raise RuntimeError("no room")

        monkeypatch.setattr(client, "TrialLine", no_room)
    with pytest.raises((RuntimeError, subprocess.CalledProcessError)):
        seal.Trial(REPO / "cases" / "h1-go.yaml", 0, out, robot="turtlebot3", way_out=WayOut(internet=False)).__enter__()
    assert not any(docker.worlds) and not (out / "world" / "world.log").exists()
    assert docker.left() == {}, docker.left()


def test_a_seal_left_twice_or_asked_twice_for_its_result_answers_as_once_and_a_call_out_of_turn_is_refused(tmp_path,
                                                                                                         monkeypatch):
    """A seal whose `__enter__` failed has left already (it calls `__exit__` itself): a second `__exit__`, a caller's
    `finally`, returns. `result()` asked again returns the result it returned. `start_agent()` and `result()` before the
    episode is open are refused, by name."""
    out = tmp_path / "run"
    docker = _Daemon(out, fails=lambda args: args[:3] == ("run", "-d", "--name") and args[3].startswith("rtb-world-"))
    monkeypatch.setattr(docker_cli, "docker", docker)
    failed = seal.Trial(CASE, 0, out, robot="crazyflie", way_out=WayOut(internet=False), camera=False)
    with pytest.raises(RuntimeError, match=r"box: refused while Made"):
        failed.box()
    with pytest.raises(RuntimeError, match=r"result: refused while Made"):
        failed.result(wait_s=0.0)
    with pytest.raises(subprocess.CalledProcessError, match="127"):
        failed.__enter__()
    failed.__exit__(None, None, None)
    assert docker.left() == {}, docker.left()

    monkeypatch.setattr(seal, "CUT_GONE_S", 0.5)
    episode = _episode(tmp_path / "twice", monkeypatch, _Docker(), cut_s=1000.0, cut_done_s=1000.04)
    first = episode.result(wait_s=0.0)
    episode._watch.end()
    assert episode.result(wait_s=0.0) is first and first["cut_delay_s"] == 0.05, first


def test_a_command_no_action_needs_cant_stall_lekiwis_host():
    """LeRobot's host parses each command on its one loop thread: without the launcher's limit, one huge message reads as a
    slow loop, void on a robot with no login, so a solver could void a run at will. The launcher's own lines on real sockets,
    made as `LeKiwiHost` makes its; `HOST_MAIN` has them."""
    from rtb.robots.lekiwi.realtime import HOST_MAIN, LIMIT_COMMANDS, MAX_COMMAND_BYTES

    assert HOST_MAIN.startswith(LIMIT_COMMANDS)
    proof = LIMIT_COMMANDS + f"""
context = zmq.Context()
commands = context.socket(zmq.PULL)
commands.setsockopt(zmq.CONFLATE, 1)
port = commands.bind_to_random_port("tcp://127.0.0.1")
assert context.socket(zmq.SUB).getsockopt(zmq.MAXMSGSIZE) == -1  # the cameras' pictures are far larger
solver = zmq.Context().socket(zmq.PUSH)
solver.connect(f"tcp://127.0.0.1:{{port}}")
solver.send(b"x" * ({MAX_COMMAND_BYTES} + 1))
assert not commands.poll(500), "too large, yet it came"
solver.send(b"y" * {MAX_COMMAND_BYTES})  # after ZeroMQ connects again
assert commands.poll(30000) and commands.recv() == b"y" * {MAX_COMMAND_BYTES}
import os
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", proof], check=True, timeout=60)


def test_a_world_with_no_gate_that_lagged_is_the_machines_so_a_run_plays_it_again():
    """Not scored, as ever, and now a void: a run's `void_of` sees it, as it does a gate's."""
    from rtb.core.voids import void_of

    record = {"problems": [], "notes": []}
    classify(record, {"client_connected": True, "clock": {"lag_flagged": True}}, "", "")
    assert not record["valid"] and "lag passed 1 s" in record["problems"][0]
    assert void_of(record["result"])["failure"] == "world_lag"
    assert record["result"]["void"]["failure"] == "world_lag"  # in the file too, for who reads that field
    again = _classified(record["result"])  # and counted once when that result is judged again
    assert again["problems"] == record["problems"], again


def _classified(result: dict) -> dict:
    record = {"problems": [], "notes": []}
    classify(record, result, "", "")
    return record


def _invalid_by(result: dict) -> list[str]:
    return _classified(result)["problems"]


def _judged(episode: seal.Trial) -> dict:
    result = episode.result(wait_s=0.0)
    episode._watch.end()
    return result


def test_a_cut_on_time_is_in_the_result_and_one_too_slow_or_never_heard_from_voids_the_episode(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "CUT_GONE_S", 0.5)
    episode = _episode(tmp_path / "on-time", monkeypatch, _Docker(), cut_s=1000.0, cut_done_s=1000.04)
    result = episode.result(wait_s=0.0)
    episode._watch.end()
    # the cutter's 1000.04 is a hundredth of /proc/uptime's, so the cut was by 1000.05 at the latest
    assert result["cut_delay_s"] == 0.05 and "void" not in result and result["disk_look_s"] is not None, result
    cut = json.loads((tmp_path / "on-time" / "machine" / "cut.json").read_text(encoding="utf-8"))
    assert cut == {"delay_s": 0.05, "how": "down"}, cut
    assert _invalid_by(result) == []

    # a cut in the same hundredth as the world's mark (/proc/uptime's 1000.00 for the mark's 1000.005) isn't early
    episode = _episode(tmp_path / "same-tick", monkeypatch, _Docker(), cut_s=1000.005, cut_done_s=1000.0)
    result = _judged(episode)
    assert result["cut_delay_s"] == 0.005 and "void" not in result, result

    episode = _episode(tmp_path / "slow", monkeypatch, _Docker(), cut_s=1000.0, cut_done_s=1000.0 + seal.CUT_WAIT_S + 0.5)
    result = episode.result(wait_s=0.0)
    episode._watch.end()
    assert result["void"]["failure"] == "cut_missed" and result["cut_delay_s"] == 1.51, result
    assert json.loads((tmp_path / "slow" / "void.json").read_text(encoding="utf-8")) == result["void"]
    assert _invalid_by(result)[0].startswith("void, cut_missed: the cut took 1.51 s"), _invalid_by(result)

    # just past the limit by the cutter's latest time is void, though /proc/uptime's own figure is 1.0 s exactly
    episode = _episode(tmp_path / "edge", monkeypatch, _Docker(), cut_s=1000.0, cut_done_s=1000.0 + seal.CUT_WAIT_S)
    result = _judged(episode)
    assert result["void"]["failure"] == "cut_missed" and result["cut_delay_s"] == 1.01, result

    episode = _episode(tmp_path / "never", monkeypatch, _Docker(), cut_s=1000.0)
    began = time.monotonic()
    result = episode.result(wait_s=0.0)
    episode._watch.end()
    assert 0.5 <= time.monotonic() - began < 5.0  # CUT_GONE_S for the cutter's word
    assert result["void"]["failure"] == "cut_missed" and result["cut_delay_s"] is None, result
    assert "the cutter hadn't cut" in _invalid_by(result)[0]

    episode = _episode(tmp_path / "uncut", monkeypatch, _Docker())  # the world never marked it
    with pytest.raises(RuntimeError, match="no cut marked"):
        episode.result(wait_s=0.0)
    with pytest.raises(RuntimeError, match="no cut marked"):  # judged again (on main, an AttributeError: no `judged`)
        episode.result(wait_s=0.0)
    episode._watch.end()


def test_the_result_waits_for_a_look_at_the_disk_after_it_so_a_write_at_the_end_is_judged(tmp_path, monkeypatch):
    monkeypatch.setattr(watching, "DISK_LOOK_S", 3600.0)  # the watch's own next look would come long after
    docker = _Docker()
    episode = _episode(tmp_path / "late", monkeypatch, docker, cut_s=1000.0, cut_done_s=1000.04)
    while not docker.looks():
        time.sleep(0.01)
    docker.sizes[AGENT] = episode.share.disk_bytes + 1  # the agent's last write, after the watch's look
    asked = time.monotonic()
    result = episode.result(wait_s=0.0)
    episode._watch.end()
    assert "void" not in result and [(s["failure"], s["container"]) for s in result["scored"]] == [("disk_cap", "agent")]
    assert docker.killed() == [AGENT]
    assert any(t >= asked for t, _ in docker.looks())
    assert all(set(names) == {ROBOT, AGENT} for _, names in docker.looks()), docker.looks()  # one look for both

    docker = _Docker()
    episode = _episode(tmp_path / "broken", monkeypatch, docker, cut_s=1000.0, cut_done_s=1000.04)
    while not docker.looks():
        time.sleep(0.01)
    docker.broken = True
    with pytest.raises(seal.Unjudged, match="the trial's watch failed") as failed:
        episode.result(wait_s=0.0)
    episode._watch.end()
    # RTB's own failure, so the run is void and run again, with the world's result kept as it was
    assert failed.value.as_result()["void"]["failure"] == "unjudged" and failed.value.scored == []
    assert failed.value.result == json.loads(
        (tmp_path / "broken" / "world" / "result.json").read_text(encoding="utf-8"))


def test_a_solvers_own_failure_found_before_the_judging_failed_still_counts_and_a_void_found_before_still_voids():
    """A solver can't leave a failure by way of RTB's: what the seal had found before its own judging failed stands, a
    void above the solver's failure, as when it judges."""
    over, gone = {"failure": "disk_cap", "why": "past its cap"}, {"failure": "host_disk_short", "why": "Docker's disk"}

    def left(void, scored) -> tuple:
        kept = seal.Unjudged(OSError("no word from Docker"), {"success": True}, void, scored).as_result()
        return kept["success"], kept["scored"], kept.get("void", {}).get("failure")

    assert left(None, [over]) == (True, [over], None)
    assert left(gone, [over]) == (True, [over], "host_disk_short")
    assert left(None, []) == (True, [], "unjudged")


def test_once_the_result_is_returned_a_look_that_finds_a_void_changes_nothing(tmp_path, monkeypatch):
    """The seal's verdict is the one it returned: Docker's disk going short after `result` has returned (the watch's
    thread still looking until the teardown, on main) wrote a `void.json` the returned result didn't hold, so the run's
    folder said void and its record valid."""
    monkeypatch.setattr(watching, "DISK_LOOK_S", 0.01)  # the watch's next look at once
    docker = _Docker()
    episode = _episode(tmp_path, monkeypatch, docker, cut_s=1000.0, cut_done_s=1000.04)
    result = episode.result(wait_s=0.0)
    docker.free = 2**30  # short, from now on
    episode._watch._thread.join(10.0)  # on main it ended at the void it found; now at the judging
    assert not episode._watch._thread.is_alive()
    assert "void" not in result and episode._watch.void is None and not (tmp_path / "void.json").exists(), result
    assert episode.result(wait_s=0.0) is result
    episode._watch.end()


@pytest.mark.parametrize("frozen", ["judged", "ended"])
def test_a_void_said_to_a_watch_once_it_has_judged_or_ended_changes_nothing(tmp_path, frozen):
    """The watch's verdict is frozen once it has judged (`result` returned it) or ended (the teardown): a void said to it
    after, as a look already under way when it judged ends with Docker's disk short, is kept nowhere, neither in its
    verdict nor in `void.json`, so the run's folder says what the returned result said."""
    watch = seal.Watch(lambda w: None, tmp_path)
    watch.start()
    if frozen == "judged":
        assert watch.judge()[0] is None
    else:
        watch.end()
    watch.void_by({"failure": "host_disk_short", "why": "found by a look under way as it judged"})
    assert watch.void is None and not (tmp_path / "void.json").exists()
    watch.stop()


def test_the_cut_is_of_the_agents_one_interface_on_the_robots_network(tmp_path, monkeypatch):
    said = {}

    def docker(*args, check=True, stderr=False, timeout=None):
        said.setdefault("calls", []).append(args)
        return "02:42:ac:12:00:03" if args[0] == "inspect" else said["exec"] if args[0] == "exec" else ""

    monkeypatch.setattr(docker_cli, "docker", docker)
    episode = seal.Trial(CASE, 0, tmp_path, robot="lekiwi", way_out=WayOut(internet=False))
    said["exec"] = "/sys/class/net/eth1/address\n"  # the agent on a second network too, the robot's second
    assert episode._robots_side(AGENT, episode.networks["robot"]) == "eth1"
    inspect, look = said["calls"][-2:]
    assert f'"{episode.networks["robot"]}"' in inspect[-2] and inspect[-1] == AGENT, inspect  # its address there
    assert look[:2] == ("exec", AGENT) and "02:42:ac:12:00:03" in look[-1], look
    for wrong in ("", "/sys/class/net/eth0/address\n/sys/class/net/eth1/address\n", "Error: No such container: x"):
        said["exec"] = wrong
        with pytest.raises(RuntimeError, match="hasn't one interface with its address"):
            episode._robots_side(AGENT, episode.networks["robot"])


def test_the_seals_setup_starts_the_cutter_in_the_agents_network_namespace_once_the_agent_is_up(tmp_path, monkeypatch):
    from rtb.hosts.realtime import AGENT_SET

    calls = []

    def docker(*args, check=True, stderr=False, timeout=None):
        calls.append(args)
        return f"{seal.NET_DEVICES}/eth0/address" if args[0] == "exec" else "10.0.0.2"

    monkeypatch.setattr(docker_cli, "docker", docker)
    episode = seal.Trial(CASE, 0, tmp_path, robot="lekiwi", way_out=WayOut(internet=False))
    episode.out_dir.mkdir(parents=True, exist_ok=True)
    episode.up = seal.Booting(SimpleNamespace(robot_name=ROBOT, robot_names={"robot": ROBOT}, tag="0b0b0b0b"))
    _watched(episode, _Docker())
    monkeypatch.setattr(episode, "_give_login", lambda agent: None)
    episode._set_up_realtime()
    episode._watch.end()
    started = [args[3] for args in calls if args[:3] == ("run", "-d", "--name")]
    assert started == [episode.boxes["robot"], episode.cutters["robot"]], started  # the agent's container first: the cutter joins it
    agent = next(args for args in calls if args[:4] == ("run", "-d", "--name", episode.boxes["robot"]))
    said = dict(b.split("=", 1) for a, b in zip(agent, agent[1:]) if a == "--label")
    # the trial's solver's box, sampled by the keeper into the stack's place in the trial's folder: the file is there
    # from the start, so one never written to is seen as one
    assert said["robotaskbench.trial"] == episode.tag and said["robotaskbench.part"] == "box", said
    assert said["robotaskbench.sample"] == "0b0b0b0b/agent_cpu.jsonl", said
    assert (episode.line.folder / "0b0b0b0b" / "agent_cpu.jsonl").exists()
    # it starts where the boxes run: off the worlds' cores and the CPUs that take a GPU's interrupts
    cpus = agent[agent.index("--cpuset-cpus") + 1]
    assert cpus and not {0, 12} & {int(c) for part in cpus.split(",") for c in part.split("-")}, cpus
    cutter = next(args for args in calls if args[:4] == ("run", "-d", "--name", episode.cutters["robot"]))
    assert cutter[cutter.index("--network") + 1] == f"container:{episode.boxes["robot"]}", cutter
    assert f"{seal.CUT_IF}=eth0" in cutter and "NET_ADMIN" in cutter, cutter
    assert (tmp_path / AGENT_SET).exists()


def test_a_slow_look_at_the_disk_makes_the_next_wait_longer(tmp_path, monkeypatch):
    monkeypatch.setattr(watching, "DISK_LOOK_S", 0.01)
    docker = _Docker(look_s=0.1)
    episode = _episode(tmp_path, monkeypatch, docker)
    deadline = time.monotonic() + 10.0
    while len(docker.looks()) < 2 and time.monotonic() < deadline:  # the wait after a slow look
        time.sleep(0.01)
    episode._watch.end()
    starts = [t for t, _ in docker.looks()]  # each look about 0.1 s (Windows' clock ticks 16 ms): the next after about 1 s,
    # where DISK_LOOK_S alone would have it 0.01 s after
    assert len(starts) >= 2 and min(b - a for a, b in zip(starts, starts[1:])) >= 0.08 / watching.DISK_LOOK_SHARE, starts
    assert 0.08 <= episode._watch.slowest < 0.5, episode._watch.slowest


def test_an_agent_past_its_disk_is_the_solvers_failure_and_dockers_own_disk_short_is_the_machines(tmp_path, monkeypatch):
    """The solver filling its own disk: the agent's container past its `Share.disk_gb`
    is stopped and the run scores `disk_cap` against the solver, a valid record with the failure among its notes. Docker's
    own disk short with no container past its cap is the machine's: void (`host_disk_short`), the agents stopped. On
    Windows that disk is a file on a drive of Windows' own, whose free space counts too. Short once the agent has passed its
    cap, it's still the solver's."""
    capped = _Docker()
    capped.sizes[AGENT] = Share().disk_bytes + 1
    result = _judged(_episode(tmp_path / "agent", monkeypatch, capped, cut_s=1000.0, cut_done_s=1000.04))
    assert "void" not in result and [(s["failure"], s["container"]) for s in result["scored"]] == [("disk_cap", "agent")]
    assert "the agent's container wrote 10.00 GiB of its own, past the 10 GiB it may" in result["scored"][0]["why"]
    assert capped.killed() == [AGENT]
    record = _classified(result)
    assert record["valid"] and f"disk_cap: {result['scored'][0]['why']}" in record["notes"], record

    short = _Docker()
    short.free = 2**30
    result = _judged(_episode(tmp_path / "short", monkeypatch, short, cut_s=1000.0, cut_done_s=1000.04))
    assert result["void"]["failure"] == "host_disk_short" and result["scored"] == [], result
    assert short.killed() == [AGENT]
    assert _invalid_by(result) == [f"void, host_disk_short: {result['void']['why']}"]

    drive = _Docker()  # the VM's disk with room, the drive it grows on without
    result = _judged(_episode(tmp_path / "drive", monkeypatch, drive, cut_s=1000.0, cut_done_s=1000.04, drive_free=2**30))
    assert result["void"]["failure"] == "host_disk_short" and result["void"]["bytes_free"] == 2**30, result

    both = _Docker()
    both.sizes[AGENT], both.free = Share().disk_bytes + 1, 2**30
    result = _judged(_episode(tmp_path / "both", monkeypatch, both, cut_s=1000.0, cut_done_s=1000.04))
    assert "void" not in result and [s["failure"] for s in result["scored"]] == ["disk_cap"], result


def test_the_robots_container_past_its_cap_is_a_logins_doing_on_a_robot_with_one_and_void_on_one_without(tmp_path,
                                                                                                        monkeypatch):
    """As the gate judges a robot's symptoms (rtb/hosts/realtime/gate.py): on a robot a solver logs in to, its container's
    writes past `disk_cap` are the solver's, scored; on one without (LeKiwi's), its own programs wrote them: void."""
    own = _Docker()
    own.sizes[ROBOT] = DISK_CAP + 1
    result = _judged(_episode(tmp_path / "own", monkeypatch, own, cut_s=1000.0, cut_done_s=1000.04))
    assert result["void"]["failure"] == "disk_cap" and result["void"]["container"] == "robot", result
    assert result["scored"] == [] and own.killed() == [ROBOT]

    login = _Docker()
    login.sizes[ROBOT] = DISK_CAP + 1
    result = _judged(_episode(tmp_path / "login", monkeypatch, login, cut_s=1000.0, cut_done_s=1000.04,
                              login="/home/pi/.rtb-login"))
    assert "void" not in result and [(s["failure"], s["container"]) for s in result["scored"]] == [("disk_cap", "robot")]
    assert login.killed() == [ROBOT] and _classified(result)["valid"]


def test_a_container_with_more_files_than_docker_can_count_is_past_its_cap_unless_docker_cant_count_the_worlds_either(
        tmp_path, monkeypatch):
    """An inode bomb (the gaming audit's item 1): millions of empty files are under any cap in bytes, but Docker walks them
    to count a container's writes, and a look that can't end must not be a runner's error, which would rerun or invalidate
    the solver's run at will. The keeper counts each container alone against the world's, which no solver writes to
    (tests/test_keeper.py), and the one that can't be counted is past its cap, as `_look_at_disks` holds it: the agent's
    and a login's are the solver's; a robot's with no login, void. If even the world's can't be counted the fault is
    Docker's, and the watch fails. A stopped container is never walked again."""
    bomb = _Docker()
    bomb.uncountable = {AGENT}
    result = _judged(_episode(tmp_path / "agent", monkeypatch, bomb, cut_s=1000.0, cut_done_s=1000.04))
    assert "void" not in result and [(s["failure"], s["container"]) for s in result["scored"]] == [("disk_cap", "agent")]
    assert "more files of its own than Docker could count" in result["scored"][0]["why"], result
    record = _classified(result)
    assert record["valid"] and f"disk_cap: {result['scored'][0]['why']}" in record["notes"], record
    assert bomb.killed() == [AGENT]
    looks = [names for _, names in bomb.looks()]
    assert looks[0] == (ROBOT, AGENT) and all(AGENT not in names for names in looks[1:]), looks

    own = _Docker()
    own.uncountable = {ROBOT}
    result = _judged(_episode(tmp_path / "own", monkeypatch, own, cut_s=1000.0, cut_done_s=1000.04))
    assert result["void"]["failure"] == "disk_cap" and result["void"]["container"] == "robot", result

    login = _Docker()
    login.uncountable = {ROBOT}
    result = _judged(_episode(tmp_path / "login", monkeypatch, login, cut_s=1000.0, cut_done_s=1000.04,
                              login="/home/pi/.rtb-login"))
    assert "void" not in result and [(s["failure"], s["container"]) for s in result["scored"]] == [("disk_cap", "robot")]

    docker_stuck = _Docker()
    docker_stuck.uncountable = {AGENT, WORLD}
    episode = _episode(tmp_path / "docker", monkeypatch, docker_stuck, cut_s=1000.0, cut_done_s=1000.04)
    with pytest.raises(RuntimeError, match="the trial's watch failed"):
        episode.result(wait_s=0.0)
    episode._watch.end()
    assert docker_stuck.killed() == []


@pytest.mark.skipif(sys.platform != "win32", reason="Docker Desktop's disk on a drive of Windows'")
def test_on_windows_the_watch_reads_the_drive_docker_desktops_disk_grows_on():
    """Docker Desktop's disk, docker_data.vhdx, wherever Docker put it on this machine: what's free on its drive is what
    the watch reads, within a GiB another process may write meanwhile."""
    (disk,) = Path(os.environ["LOCALAPPDATA"], "Docker").rglob("docker_data.vhdx")
    assert docker_cli.desktop_drive_free() == pytest.approx(shutil.disk_usage(disk).free, abs=2**30)


def test_the_seal_asks_for_its_solvers_box_and_its_cameras_and_gives_its_stack_its_trials_line(tmp_path, monkeypatch):
    """The seal's trial asks the keeper for its solver's box at the run's limits (F2) and for the robot's cameras
    as it draws them: its kit's, at its case's rate or at the seal's own camera option's in its place, and none
    with its camera off. Its stack is given the trial's line, and asks for no room of its own."""
    from rtb.trial import stack as container
    from rtb.hosts.realtime.asks import CameraAsk

    monkeypatch.setattr(docker_cli, "docker", _Docker())

    class Given(Exception):
        pass

    def stack(*args, **kw):
        raise Given(kw.get("line"))

    monkeypatch.setattr(container, "Stack", stack)
    monkeypatch.setattr(seal, "prepare_camera", lambda case_path, seed: None)
    monkeypatch.setattr(seal.Trial, "__exit__", lambda *exc: None)
    episode = seal.Trial(CASE, 0, tmp_path / "seal", robot="pupper", share=Share(cpus=2))
    with pytest.raises(Given) as given:
        episode.__enter__()
    assert given.value.args[0] is episode.line and list(KeeperHere.active.trials) == [episode.tag]
    (box,) = KeeperHere.active.asked(episode.tag).boxes
    assert (box.cpus, box.memory_gb) == (2.0, Share().memory_gb)
    episode.line.close()
    for camera, hz in ((True, 5.0), ({"hz": 2}, 2.0), (False, None)):
        episode = seal.Trial(CASE, 0, tmp_path / str(hz), robot="lekiwi", camera=camera)
        drawn = episode._camera_ask() if camera else None
        assert drawn == (hz and CameraAsk("lekiwi", "house", ("front 640 x 480", "wrist 480 x 640"), hz))
        assert ("no camera" in episode.ask().kind) == (hz is None)


def test_an_agents_interface_gone_with_its_container_at_the_cut_is_cut_and_one_that_wont_go_down_is_void(tmp_path,
                                                                                                        monkeypatch):
    """The joined gate's failure (6 November): the watch stopped the agent's container at its disk's cap, Docker took its
    interface on the robot's network away with it, and the cutter's `ip link set ... down` then found nothing to take
    down and never wrote its word, so the seal voided the run `cut_missed` where the solver had failed. Now the cutter says
    how the cut went (`CutHow`) and the seal judges it: an interface gone is cut (nothing of the agent's is on the robot's
    network), so the run is the solver's `disk_cap`; one still there that wouldn't go down is void."""
    capped = _Docker()
    capped.sizes[AGENT] = Share().disk_bytes + 1
    result = _judged(_episode(tmp_path / "gone", monkeypatch, capped, cut_s=1000.0, cut_done_s=1000.04, how="gone"))
    assert "void" not in result and [s["failure"] for s in result["scored"]] == ["disk_cap"], result
    cut = json.loads((tmp_path / "gone" / "machine" / "cut.json").read_text(encoding="utf-8"))
    assert cut == {"delay_s": 0.05, "how": "gone"}, cut
    assert _classified(result)["valid"]

    result = _judged(_episode(tmp_path / "failed", monkeypatch, _Docker(), cut_s=1000.0, cut_done_s=1000.04, how="failed"))
    assert result["void"]["failure"] == "cut_missed" and "couldn't take the box's interface" in result["void"]["why"]
    assert _invalid_by(result) == [f"void, cut_missed: {result['void']['why']}"]

    for half in ("1000.04", "1000.04 go", ""):  # half written: not yet the cutter's word
        (tmp_path / "half").write_text(half, encoding="ascii")
        assert seal._cut_done(tmp_path / "half") is None
    # the script says `gone` only where the interface's own entry is missing, after `ip` couldn't take it down
    script = seal.cutter_script("cut", seal.CUT_DONE)
    assert script.index(f'ip link set "${seal.CUT_IF}" down; then how=down') < script.index(
        f'elif [ ! -e "{seal.NET_DEVICES}/${seal.CUT_IF}" ]; then how=gone; else how=failed; fi'), script


def test_off_the_real_time_host_the_keeper_hears_what_a_trials_cameras_drew_by_their_own_reports(tmp_path,
                                                                                                    monkeypatch):
    """Off the real-time host no gate writes a robot's word for the keeper (rtb/hosts/realtime/evidence.py), so a
    trial that ends tells it what its cameras drew in each second by their own reports in its result, each side's in a
    match (evidence.py's `drawing_s`), which the keeper counts on the device that drew them (rtb/keeper/room.py's
    drawing). A result with no camera's report says nothing. Until 1 December 2026 a Crazyflie's was never said, and
    counted as none."""
    told = []
    keeper = KeeperHere.active.keeper
    monkeypatch.setattr(keeper, "ended", lambda ident, what, draw_s=None, real=keeper.ended: (
        told.append(draw_s), real(ident, what, draw_s))[1])
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: "")
    one = {"draw_ms_median": 2.0, "hz": 5.0, "frames": 100}
    for n, result in enumerate(({"plant": {"camera": one}},
                                {"sides": {"a": {"plant": {"camera": one}},
                                           "b": {"plant": {"camera": {**one, "draw_ms_median": 4.0}}}}},
                                {"plant": {}})):
        off = seal.Trial(CASE, 0, tmp_path / str(n), robot="crazyflie", way_out=WayOut(internet=False), camera=True)
        assert off.realtime is None
        off.out_dir.mkdir(parents=True)
        off.line = client.TrialLine(off.tag, off.ask())  # as `__enter__` leaves it, judged
        off.line.boot()
        off.line.up()
        off.life.state = seal.L.Judged(result)
        off.__exit__(None, None, None)
        teardown = off.out_dir / "machine" / "teardown.log"
        assert not teardown.exists(), teardown.read_text()
    assert told == [0.01, 0.03, None], told


def test_a_box_has_its_share_a_guarantee_the_keeper_counts_and_a_cap_docker_holds_it_to(tmp_path, monkeypatch):
    """A box's share (rtb/box/share.py): by default 1 CPU and 2 GiB guaranteed, which is what the machine's keeper
    counts for it and its weight among the boxes, and 4 CPUs and 8 GiB at the most, with no swap beside it, which is
    what Docker holds it to; a run sets other figures (a solver's `share`), a cap never under its guarantee, and the
    record keeps them. On the real-time host and off it, a box has a limit on its processes and no log."""
    from rtb.box.solver import Solver

    calls = []
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: calls.append(args) or "")

    def held(args) -> dict:
        return {flag: args[args.index(flag) + 1]
                for flag in ("--cpus", "--cpu-shares", "--memory", "--memory-swap", "--memory-reservation")}

    off = seal.Trial(CASE, 0, tmp_path, robot="crazyflie", way_out=WayOut(internet=False), camera=False)
    assert off.realtime is None  # off the real-time host: its box is started when asked for
    off.life.state, off.up = seal.L.Held(), seal.Up({"robot": "10.0.0.2"})  # as `__enter__` leaves it
    _watched(off, _Docker())
    off.box()
    (run,) = [args for args in calls if args[:4] == ("run", "-d", "--name", off.boxes["robot"])]
    assert held(run) == {"--cpus": "4", "--cpu-shares": "1024", "--memory": "8192m", "--memory-swap": "8192m",
                         "--memory-reservation": "2048m"}, run
    assert off.share.block() == {"cpus": 1.0, "memory_gb": 2.0, "most_cpus": 4.0, "most_memory_gb": 8.0,
                                 "disk_gb": 10.0}
    assert "--pids-limit" in run and run[run.index("--log-driver") + 1] == "none", run  # what PID 1 prints is counted nowhere
    (box,) = off.ask().boxes
    assert (box.cpus, box.memory_gb, box.most_cpus, box.most_memory_gb) == (1.0, 2.0, 4.0, 8.0)  # the guarantee is counted

    more = Share(cpus=6, memory_gb=12, disk_gb=1)  # a guarantee past the default cap raises the cap with it
    on = seal.Trial(CASE, 0, tmp_path, robot="lekiwi", share=more, way_out=WayOut(internet=False), camera=False)
    assert held(on._box_args("robot")) == {"--cpus": "6", "--cpu-shares": "6144", "--memory": "12288m",
                                           "--memory-swap": "12288m", "--memory-reservation": "12288m"}
    assert more.disk_bytes == 2**30 and "6 CPUs and 12 GB of memory to itself." in more.told()
    assert "may use up to 4 CPUs and 8 GB" in Share().told()
    for wrong, why in (({"cpus": 0}, "positive number"), ({"memory_gb": -1.0}, "positive number"),
                       ({"disk_gb": "10"}, "positive number"), ({"cpus": 2, "most_cpus": 1}, "no less than"),
                       ({"gpu": "yes"}, "true or false")):
        with pytest.raises(ValueError, match=why):
            Share(**wrong)
    Solver.of({"name": "mine", "share": {"cpus": 2, "disk_gb": 20}})
    with pytest.raises(ValueError, match="solver mine: .*no less than"):
        Solver.of({"name": "mine", "share": {"memory_gb": 4, "most_memory_gb": 2}})
