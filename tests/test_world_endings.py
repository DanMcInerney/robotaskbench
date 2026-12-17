"""How a world starts and ends is told by type in its run folder, and never by the text it prints (rtb/core/ending.py).

The world here is the real entry, `python -m rtb.trial`'s own `main`, in a process of its own, with only its plant a
stand-in that fails (`ENTRY`), and what it leaves (its record, its exit code, what it printed) is the real hosts' to
read: the seal's, with Docker a stand-in (tests/test_seal_verdict.py's `_Daemon`), and the unsealed runner's. Until 30
November 2026 each test of a failed boot printed the word the seal looked for itself, and the entry had stopped printing
it, so no sealed robot's failed boot was tried again and nothing said so.

A signal to that entry, its world hung where each test needs it (`HANGS`), does what rtb/trial/world.py says in each phase;
its owner's stop while it serves is tests/test_episode_end.py's.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from test_seal_verdict import CASE, _Daemon, _real_time_room, world_fails_to_boot

from rtb.core import lifeline
from rtb.core.bridge import free_endpoint
from rtb.core.ending import (BootFailed, MachineUnready, Stopped, WorldBootFailed, WorldCrashed, WorldKilled,
                             WorldRefused, WorldServed, WorldUnready, clear, read, tell, telling)
from rtb.core.world import REPO
from rtb.fake.plant import KinematicPlant
from rtb.hosts import docker_cli
from rtb.hosts.child import Child
from rtb.hosts.room import NoRoom
from rtb.trial import trial as seal
from rtb.core.world import REPO as _REPO

PREFLIGHT = _REPO / "tests" / "fixtures" / "p00.yaml"

pytestmark = pytest.mark.contract

# The real entry with a plant that fails as the first argument says: as it's made, a robot that doesn't boot or a
# machine whose GPU is too busy, or once it is served, a program of it that has gone (as a kit's firmware can)
ENTRY = '''
import sys

import rtb.engines
from rtb.hosts.realtime import BootFailed
from rtb.hosts.room import NoRoom

real, fails = rtb.engines.plant_factory, sys.argv.pop(1)


def plant_factory(case, **how):
    def make(**more):
        if fails == "boot":
            raise BootFailed("not booted after 120 s; exits {'main': 1}")
        if fails == "room":
            raise NoRoom("the GPU is too busy for another renderer: 91 °C (limit 85)")
        plant = real(case, **how)(**more)

        def step(*args, **kw):
            raise RuntimeError("the firmware's process is gone")

        plant.step = step
        return plant

    return make


rtb.engines.plant_factory = plant_factory
from rtb.trial.world import main  # noqa: E402

sys.exit(main(sys.argv[1:]))
'''


@pytest.fixture
def entry(tmp_path) -> Path:
    script = tmp_path / "entry.py"
    script.write_text(ENTRY, encoding="utf-8")
    return script


def _environment() -> dict:
    return {**os.environ, "PYTHONPATH": str(REPO)}  # this tree's code, as a world's container has it


class _RealWorlds(_Daemon):
    """The daemon, whose worlds are the real entry run to its end (`ENTRY`, failing by `fails_by`): each one's exit code,
    output and folder are its own."""

    def __init__(self, out: Path, script: Path, fails_by: str):
        super().__init__(out)
        self.script, self.fails_by, self.ran = script, fails_by, {}

    def start_world(self, name: str, args: tuple) -> None:
        # as in its container, but for its folder and the two sockets it makes there, which are the test's own here
        served = {"/out": str(self.out), seal.REALTIME_ENDPOINT: f"ipc://{self.out}/world/bridge",
                  f"{seal.WORLD_BOX}/{seal.TASKS}": str(self.out / "box" / seal.TASKS)}
        serve = [served.get(a, a) for a in args[args.index("rtb.trial") + 1:]]
        self.ran[name] = subprocess.run([sys.executable, str(self.script), self.fails_by, *serve], cwd=REPO, text=True,
                                        env=_environment(), capture_output=True, timeout=60)

    def state(self, name: str) -> tuple[bool, int, bool]:
        return (False, self.ran[name].returncode, False) if name in self.ran else super().state(name)

    def log(self, name: str) -> str:
        return self.ran[name].stdout + self.ran[name].stderr if name in self.ran else super().log(name)


def test_a_real_worlds_failed_boot_is_read_by_the_seal_and_tried_once_more_with_new_containers(tmp_path, monkeypatch, keeper_here,
                                                                                               entry):
    """A sealed TurtleBot3 whose boot fails, its world the real entry: `main` says the error in a line without its type
    and exits 2, as it does any refusal, and the seal still reads a failed boot: a second world is started, and the
    second's `BootFailed` is the episode's. On the old code the seal raised a plain error after one world."""
    out = tmp_path / "run"
    docker = _RealWorlds(out, entry, "boot")
    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.3)
    _real_time_room(monkeypatch)
    with pytest.raises(BootFailed, match="not booted after 120 s") as failed:
        seal.Trial(REPO / "tests" / "fixtures" / "c01.yaml", 0, out, robot="turtlebot3").__enter__()
    assert failed.value.failure == "boot_failed" and len(docker.worlds) == 2
    for world in docker.ran.values():
        assert world.returncode == 2 and "not booted after 120 s" in world.stderr and "BootFailed" not in world.stderr
    assert isinstance(read(out / "boot-1"), WorldBootFailed) and isinstance(read(out), WorldBootFailed)
    assert docker.left() == {}, docker.left()
    # and its life, as its record has it (rtb/trial/life.py): no test read a real trial's events.jsonl until 2 December
    moves = [(e["state"], e.get("n")) for e in lifeline.read(out) if e["by"] == "trial"]
    assert moves == [("admitted", None), ("booting", 1), ("booting", 2), ("gone", None)], moves


class _EndsAsAsked(_Daemon):
    """The daemon, whose world ends at the moment its host asks whether it runs: after any look at its log or its folder
    that came first."""

    over = False

    def start_world(self, name: str, args: tuple) -> None:
        pass

    def state(self, name: str) -> tuple[bool, int, bool]:
        if not self.over:
            world_fails_to_boot(self.out)
            self.over = True
        return False, 2, False

    def log(self, name: str) -> str:
        return "BootFailed: gap_missed" if self.over else ""


def test_a_world_that_ends_between_its_hosts_two_looks_is_still_read(tmp_path, monkeypatch):
    """The folder is read only once the world is seen to have stopped (`Stopped.of`). The old code read the log, then
    asked Docker whether the world ran: one that failed its boot between the two was a world that stopped for no reason
    it gave, and was never tried again."""
    docker = _EndsAsAsked(tmp_path)
    monkeypatch.setattr(docker_cli, "docker", docker)
    episode = seal.Trial(CASE, 0, tmp_path, robot="crazyflie")
    docker_cli.run_container(episode.world)
    with pytest.raises(BootFailed, match="gap_missed"):
        episode._wait_ready(5.0)


@pytest.mark.parametrize("state, told, raised, failure", [
    ((False, 137, True), None, WorldKilled, "memory_killed"),  # it said nothing: Docker's word is all there is
    ((True, 0, True), None, WorldKilled, "memory_killed"),  # never ready, with a process of it killed
    ((True, 0, False), None, TimeoutError, None),  # never ready, with nothing to say the machine was why
    ((False, 1, False), None, RuntimeError, None),  # it ended without a word
    ((False, 2, False), NoRoom("its camera's GPU"), MachineUnready, "no_room"),
    ((False, 2, False), ValueError("it has no wire"), RuntimeError, None),
    ((False, 1, False), KeyError("a bug"), RuntimeError, None),  # a crash would only crash again
])
def test_only_what_the_machine_did_to_a_world_before_it_was_ready_is_a_void(tmp_path, monkeypatch, state, told, raised,
                                                                           failure):
    docker = _Daemon(tmp_path)
    docker.start_world = lambda name, args: None
    docker.state = lambda name: state
    monkeypatch.setattr(docker_cli, "docker", docker)
    episode = seal.Trial(CASE, 0, tmp_path, robot="crazyflie")
    docker_cli.run_container(episode.world)
    if told is not None:
        with pytest.raises(type(told)), telling(tmp_path):
            raise told
    with pytest.raises(raised) as failed:
        episode._wait_ready(0.1)
    assert isinstance(failed.value, MachineUnready) is (failure is not None), failed.value
    assert getattr(failed.value, "failure", None) == failure
    assert told is None or str(told) in str(failed.value)  # a person is told why


def _entry_runs(monkeypatch, script: Path, fails_by: str) -> None:
    """The unsealed runner's worlds are the real entry failing by `fails_by`."""
    from rtb.testing import served as serve

    def start(cmd, **kw):
        assert cmd[1:3] == ["-m", "rtb.trial"], cmd
        return Child([cmd[0], str(script), fails_by, *cmd[3:]], **{**kw, "env": {**kw["env"], **_environment()}})

    monkeypatch.setattr(serve, "Child", start)


def test_an_unsealed_world_that_ends_before_its_ready_raises_why_at_once(tmp_path, monkeypatch, entry):
    """Its process is watched as its ready line is, so a world that can't start doesn't cost its whole wait (30 s here,
    12 minutes for MuJoCo's), and says why: refused before it knew its run's folder, which leaves no record, crashed
    (its address is taken), or found the machine unready, which is a void."""
    import zmq

    from rtb.testing import served as serve

    folders = iter(range(3))

    def world(robot: str = "point") -> tuple[Path, serve.WorldServer]:
        out = tmp_path / str(next(folders))
        out.mkdir()
        return out, serve.WorldServer(PREFLIGHT, robot, 0, "fake", out)

    out, refused = world("nosuch")
    with pytest.raises(RuntimeError, match="(?s)exit code 2.*nosuch"):
        refused.wait_ready()
    assert read(out) is None

    with zmq.Context.instance().socket(zmq.REP) as taken:
        taken.bind(address := free_endpoint())
        monkeypatch.setattr(serve, "free_endpoint", lambda: address)
        out, crashed = world()
        with pytest.raises(RuntimeError, match="(?i)address.*in use") as failed:
            crashed.wait_ready()
        assert isinstance(read(out), WorldCrashed) and not isinstance(failed.value, MachineUnready)
    monkeypatch.undo()

    _entry_runs(monkeypatch, entry, "room")
    out, unready = world()
    with pytest.raises(MachineUnready, match="too busy for another renderer") as failed:
        unready.wait_ready()
    assert failed.value.failure == "no_room" and isinstance(read(out), WorldUnready)


def test_the_first_ending_is_the_runs_and_only_a_world_that_isnt_ready_can_fail_to_start(tmp_path):
    """The boot's edge tells a failed boot and whatever runs the world says the same or less after it; another world's
    words are cleared as a new one starts; and once ready, even the machine's own error or a refusal is a crash."""
    with pytest.raises(RuntimeError), telling(tmp_path) as world:
        tell(tmp_path, BootFailed("gap_missed").ending())  # rtb/hosts/realtime/kit.py's
        raise RuntimeError("the boot failed")
    assert read(tmp_path) == WorldBootFailed("gap_missed")
    assert Stopped.of(tmp_path, 2).start_error("").failure == "boot_failed"
    with pytest.raises(RuntimeError, match="no move from WorldRefused to Ready"):
        world.ready({})  # it has ended

    with pytest.raises(ValueError), telling(tmp_path):
        assert read(tmp_path) is None
        raise ValueError("it has no wire")
    assert isinstance(read(tmp_path), WorldRefused)
    with pytest.raises(NoRoom), telling(tmp_path) as world:
        world.ready({"ready": "tcp://127.0.0.1:7555"})
        raise NoRoom("too late to be a start's")
    assert (read(tmp_path).type, read(tmp_path).why) == ("NoRoom", "too late to be a start's")
    assert isinstance(read(tmp_path), WorldCrashed)
    with telling(tmp_path) as world:
        assert not (tmp_path / "world" / seal.READY).exists()
        world.ready({"ready": "tcp://127.0.0.1:7555"})
    assert read(tmp_path) == WorldServed() and (tmp_path / "world" / seal.READY).exists()


# ------------------------------------------------------------------------------------------------- a folder used again
@pytest.mark.parametrize("ready", [False, True])
def test_a_run_in_a_used_folder_is_never_given_the_run_befores_result(tmp_path, ready):
    """A finished run's folder, its task done, used again by the unsealed runner, which looks for `result.json` from its
    world's start on. Asked at once, or once its world is ready, it has none yet. It returned the run before's: asked
    at once, it killed a world that had hardly started; asked once it was ready, the signal that lets a finished world
    go stopped the new episode, and left a result that said its owner had."""
    from rtb.testing import served as serve

    (tmp_path / "world").mkdir()
    (tmp_path / "world" / "result.json").write_text(json.dumps({"success": True}), encoding="utf-8")
    world = serve.WorldServer(PREFLIGHT, "point", 0, "fake", tmp_path)
    try:
        if ready:
            world.wait_ready()
        assert world.result(wait_s=0.0) is None
    finally:
        world.proc.end()
    assert not (tmp_path / "world" / "result.json").exists()


def test_every_world_starts_by_removing_another_runs_result_with_its_words_and_nothing_else(tmp_path):
    """Each host does before its boot (`clear`), and the world's own process as it starts, whoever runs it (`telling`):
    the world's words and its result go from the folder's `world/`, and nothing else of the folder's."""
    def used() -> None:
        (tmp_path / "world").mkdir(exist_ok=True)
        for name in (f"world/{seal.READY}", "world/ended.json", "world/result.json", "world/poses.jsonl",
                     "trial.json", "result.json"):
            (tmp_path / name).write_text("{}", encoding="utf-8")

    def left() -> list[str]:
        return sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())

    used()
    clear(tmp_path)
    assert left() == ["result.json", "trial.json", "world/poses.jsonl"]
    used()
    with telling(tmp_path) as world:
        assert left() == ["result.json", "trial.json", "world/poses.jsonl"]
        world.ready({})


# ------------------------------------------------------------------------------------------------------ a signal
# The real entry, as a script's background job starts it (SIGINT ignored), whose fake world waits for good, or for a line
# on its stdin, where the first argument says (a "+"-joined list), once it has said where it is
# (its hang is many short waits: a signal sent as one long wait begins can stay unseen until the next signal. Sent the
# moment the world said where it was, that was 41 of 600 under load on a DGX Spark, 30 November 2026; 50 ms later, 0 of 600.
# It also happened in plain Python holding only a ZeroMQ socket, with none of RTB's code: 7 of 600)
HANGS = '''
import signal
import sys
import threading

signal.signal(signal.SIGINT, signal.SIG_IGN)
from rtb.fake.plant import KinematicPlant

hangs = sys.argv.pop(1).split("+")
wheres = {"boot": (KinematicPlant, "reset"), "close": (KinematicPlant, "close")}


def hung(where):
    def hang(*args, **kw):
        print(f"at {where}", flush=True)
        if where == "close" and hangs == ["close"]:
            sys.stdin.readline()
            print("closed", flush=True)
        else:  # for good, a little at a time: see below
            while True:
                threading.Event().wait(0.05)

    return hang


for where in hangs:
    setattr(*wheres[where], hung(where))
from rtb.trial.world import main  # noqa: E402

sys.exit(main(sys.argv[1:]))
'''
FIXTURES = Path(__file__).parent / "fixtures"


class _Hung:
    """`python -m rtb.trial` in a process of its own that hangs where `hangs` says (`HANGS`). No client ever comes: it waits for
    none, so it saves its result as soon as it is ready. One that a signal doesn't end is killed by `HUNG_S`, whatever the
    test waits for then, so a failure is a failure and not a suite that hangs; nothing else here is timed."""

    HUNG_S = 30.0

    def __init__(self, tmp_path: Path, hangs: str):
        (tmp_path / "hangs.py").write_text(HANGS, encoding="utf-8")
        self.out = tmp_path / "run"
        self.proc = subprocess.Popen(
            [sys.executable, str(tmp_path / "hangs.py"), hangs, str(FIXTURES / "f01.yaml"), "--endpoint",
             free_endpoint(), "--run-dir", str(self.out), "--first-request-timeout", "0"],
            cwd=REPO, env=_environment(), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True)
        self.guard = threading.Timer(self.HUNG_S, self.proc.kill)

    def __enter__(self):
        self.guard.start()
        return self

    def __exit__(self, *exc):
        self.guard.cancel()
        self.proc.kill()
        self.proc.communicate()

    def until(self, says: str) -> None:
        assert any(line.strip() == says for line in self.proc.stdout), f"it ended before it said {says!r}"

    def ends(self, says: str | None = None) -> tuple[int, str, str]:
        """Its exit code and the rest of its output, `says` sent to it first."""
        out, err = self.proc.communicate(says)
        return self.proc.returncode, out, err


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("where", ["boot"])
def test_one_signal_ends_a_world_that_is_stuck_before_it_serves(tmp_path, where, number):
    """In its boot: there is nothing to save, so it ends at once, says so, and tells its host it did not serve. The
    signal only set the bridge's stop, which nothing reads until the boot is over; and before that, SIGINT was still
    ignored in a script's background job."""
    with _Hung(tmp_path, where) as world:
        world.until(f"at {where}")
        world.proc.send_signal(number)
        code, _, err = world.ends()
    assert code == 130 and "interrupted before it served" in err and "Traceback" not in err, err
    told = read(world.out)
    assert isinstance(told, WorldCrashed) and told.type == "KeyboardInterrupt", told
    assert not (world.out / "world" / "result.json").exists() and not (world.out / "world" / seal.READY).exists()


def test_a_second_signal_cuts_short_what_a_stuck_boots_first_began_to_close(tmp_path):
    with _Hung(tmp_path, "boot+close") as world:
        world.until("at boot")
        world.proc.send_signal(signal.SIGTERM)
        world.until("at close")  # what was made is closed, and that is stuck too
        world.proc.send_signal(signal.SIGTERM)
        code, _, err = world.ends()
    assert code == 130 and "interrupted before it served" in err and isinstance(read(world.out), WorldCrashed), err


@pytest.mark.parametrize("signals", [(signal.SIGTERM,), (signal.SIGINT, signal.SIGTERM)])
def test_a_world_that_closes_finishes_after_one_signal_and_ends_at_a_second(tmp_path, signals):
    """Its result is saved, and it closes its plant, which writes the cameras' last pictures. One signal there is how
    its host lets it go (the seal's `docker stop`), and cuts nothing short. A second ends a close that is stuck, its
    result as it was. (Two numbers, since one sent twice can come once.) No number of them ended it before."""
    with _Hung(tmp_path, "close") as world:
        world.until("at close")
        saved = (world.out / "world" / "result.json").read_bytes()
        for number in signals:
            world.proc.send_signal(number)
        if len(signals) == 1:
            code, out, err = world.ends("go on\n")
            assert "closed" in out and code == 1 and read(world.out) == WorldServed(), (code, err)
        else:
            code, out, err = world.ends()
            assert code == 130 and "interrupted as it closed" in err, (code, err)
            assert "closed" not in out and read(world.out).type == "KeyboardInterrupt"
    assert (world.out / "world" / "result.json").read_bytes() == saved and "stopped_by" not in json.loads(saved)


def test_the_world_puts_the_signals_back_as_they_were_however_it_ends(tmp_path, monkeypatch):
    """The world's `main` runs in other programs too, this one among them: after a served run, a refused one and an
    interrupted one, each signal does what it did. The bridge's handlers stayed, so nothing but SIGKILL ended that
    program."""
    from rtb.trial.world import main

    def interrupted(self, *args, **kw):
        signal.raise_signal(signal.SIGTERM)

    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    serve = [str(FIXTURES / "f01.yaml"), "--endpoint", free_endpoint(), "--run-dir", str(tmp_path),
             "--first-request-timeout", "0"]
    # served, and failed with no client; or void where a busy machine kept the world 75 ms late (on 1 December 2026,
    # beside eighteen workers): served all the same. Then refused (2).
    for args, codes in ((serve, (1, 2)), ([*serve, "--wire", "127.0.0.1"], (2,))):
        assert main(args) in codes and {number: signal.getsignal(number) for number in before} == before
    monkeypatch.setattr(KinematicPlant, "reset", interrupted)
    assert main(serve) == 130 and {number: signal.getsignal(number) for number in before} == before
