"""How a world starts and ends is told by type in its run's folder, never by the text it prints. Most worlds here are
the real entry (`python -m rtb.trial`) in a process of its own, with a plant that fails or hangs where the test
says."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from daemon import Daemon

from rtb.core import lifeline
from rtb.core.ending import (
    Stopped,
    WorldBootFailed,
    WorldCrashed,
    WorldRefused,
    WorldServed,
    clear,
    ending_of,
    read,
    tell,
    telling,
)
from rtb.core.world import REPO
from rtb.fake.plant import KinematicPlant
from rtb.hosts import docker_cli
from rtb.hosts.room import BootFailed, MachineUnready, NoRoom, WorldKilled
from rtb.trial import trial as seal

FIXTURES = Path(__file__).parent / "fixtures"
ENVIRONMENT = {**os.environ, "PYTHONPATH": str(REPO)}  # this tree's code, as a world's container has it

# The entry with a robot that doesn't boot
UNBOOTED = '''
import sys

import rtb.engines
from rtb.hosts.realtime import BootFailed


def plant_factory(case, **how):
    def make(**more):
        raise BootFailed("not booted after 120 s; exits {'main': 1}")

    return make


rtb.engines.plant_factory = plant_factory
from rtb.trial.world import main  # noqa: E402

sys.exit(main(sys.argv[1:]))
'''


class _RealWorlds(Daemon):
    """The daemon, whose worlds are the entry run to its end: each one's exit code, output and folder are its own."""

    def start_world(self, name: str, args: tuple) -> None:
        self.ran = getattr(self, "ran", {})
        served = {"/out": str(self.out), f"robot={seal.WORLD_BOX}/{seal.TASKS}": f"robot={self.out / seal.TASKS}"}
        serve = [served.get(a, a) for a in args[args.index("rtb.trial") + 1:]]
        self.ran[name] = subprocess.run([sys.executable, "-c", UNBOOTED, *serve], cwd=REPO, text=True, env=ENVIRONMENT,
                                        capture_output=True, timeout=60)

    def state(self, name: str) -> tuple[bool, int, bool]:
        return (False, self.ran[name].returncode, False) if name in self.worlds else super().state(name)

    def log(self, name: str) -> str:
        return self.ran[name].stdout + self.ran[name].stderr if name in self.worlds else ""


def test_a_real_worlds_failed_boot_is_tried_once_more_with_new_containers(tmp_path, monkeypatch):
    out = tmp_path / "run"
    docker = _RealWorlds(monkeypatch, out)
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.3)
    with pytest.raises(BootFailed, match="not booted after 120 s") as failed:
        seal.Trial(FIXTURES / "c01.yaml", 0, out, robot="turtlebot3").__enter__()
    assert failed.value.failure == "boot_failed" and len(docker.worlds) == 2
    for world in docker.ran.values():
        assert world.returncode == 2 and "not booted after 120 s" in world.stderr and "BootFailed" not in world.stderr
    assert isinstance(read(out / "boot-1"), WorldBootFailed) and isinstance(read(out), WorldBootFailed)
    assert docker.kinds == {}, docker.kinds
    moves = [(e["state"], e.get("n")) for e in lifeline.read(out) if e["by"] == "trial"]
    assert moves == [("admitted", None), ("booting", 1), ("booting", 2), ("gone", None)], moves


@pytest.mark.parametrize("state, told, raised, failure", [
    ((False, 2, False), BootFailed("gap_missed"), BootFailed, "boot_failed"),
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
    """The world here ends at the moment its host asks whether it runs, so what it told is read after that."""
    docker = Daemon(monkeypatch, tmp_path)
    docker.start_world = lambda name, args: None

    def ends(name: str) -> tuple:
        if told is not None:
            with pytest.raises(type(told)), telling(tmp_path):
                raise told
        return state

    docker.state = ends
    episode = seal.Trial(FIXTURES / "w01.yaml", 0, tmp_path, robot="holybro_x500")
    docker_cli.run_container(episode.world)
    with pytest.raises(raised) as failed:
        episode._wait_ready(0.1)
    assert isinstance(failed.value, MachineUnready) is (failure is not None), failed.value
    assert getattr(failed.value, "failure", None) == failure
    assert told is None or str(told) in str(failed.value)  # a person is told why


def test_the_first_ending_is_the_runs_and_only_a_world_that_isnt_ready_can_fail_to_start(tmp_path):
    """Once a world is ready, even the machine's own error or a refusal is a crash."""
    with pytest.raises(RuntimeError), telling(tmp_path):
        tell(tmp_path, ending_of(BootFailed("gap_missed")))  # rtb/hosts/realtime/kit.py's
        raise RuntimeError("the boot failed")
    assert read(tmp_path) == WorldBootFailed("gap_missed")
    assert Stopped.of(tmp_path, 2).start_error("").failure == "boot_failed"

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


def test_every_world_starts_by_removing_another_runs_result_with_its_words_and_nothing_else(tmp_path):
    """A folder may be used again. Its host clears it before the boot, and so does the world's process as it starts."""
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


# ----------------------------------------------------------------------------------------------------------- a signal
# The entry as a script's background job starts it (SIGINT ignored), whose fake world waits, once it has said where it
# is, for good, or for a line on its stdin. It waits many short times: a signal sent as one long wait begins can stay
# unseen until the next signal, in plain Python too.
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
        else:
            while True:
                threading.Event().wait(0.05)

    return hang


for where in hangs:
    setattr(*wheres[where], hung(where))
from rtb.trial.world import main  # noqa: E402

sys.exit(main(sys.argv[1:]))
'''
ALONE = ["--seed", "0", "--tasks", "robot=out-tasks", "--first-word-s", "0"]  # nobody comes, so it ends once ready


class _Hung:
    """The entry, hung where `hangs` says. Nobody comes, so it saves its result as soon as it is ready. One that a
    signal doesn't end is killed after 30 s."""
    def __init__(self, tmp_path: Path, hangs: str):
        self.out = tmp_path / "run"
        self.proc = subprocess.Popen(
            [sys.executable, "-c", HANGS, hangs, str(FIXTURES / "f01.yaml"), *ALONE, "--run-dir", str(self.out)],
            cwd=tmp_path, env=ENVIRONMENT, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True)
        self.guard = threading.Timer(30.0, self.proc.kill)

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
@pytest.mark.parametrize("hangs", ["boot", "boot+close"])  # closing what was made is stuck too: a second signal ends it
def test_a_signal_ends_a_world_stuck_in_its_boot(tmp_path, hangs, number):
    """There is nothing to save: it ends, says so, and tells its host that it did not serve."""
    with _Hung(tmp_path, hangs) as world:
        for where in hangs.split("+"):
            world.until(f"at {where}")
            world.proc.send_signal(number)
        code, _, err = world.ends()
    assert code == 130 and "Traceback" not in err and (hangs != "boot" or "stopped by Ctrl-C" in err), err
    told = read(world.out)
    assert isinstance(told, WorldCrashed) and told.type == "KeyboardInterrupt", told
    assert not (world.out / "world" / "result.json").exists() and not (world.out / "world" / seal.READY).exists()


@pytest.mark.parametrize("signals", [(signal.SIGTERM,), (signal.SIGINT, signal.SIGTERM)])
def test_a_world_that_closes_finishes_after_one_signal_and_ends_at_a_second(tmp_path, signals):
    """Its result is saved, and closing writes the cameras' last pictures. One signal there is how its host lets it go.
    A second ends a close that is stuck, its result as it was. They are two numbers, since one sent twice can come
    once."""
    with _Hung(tmp_path, "close") as world:
        world.until("at close")
        saved = (world.out / "world" / "result.json").read_bytes()
        for number in signals:
            world.proc.send_signal(number)
        if len(signals) == 1:
            code, out, err = world.ends("go on\n")
            assert "closed" in out and code == 0 and read(world.out) == WorldServed(), (code, err)
        else:
            code, out, err = world.ends()
            assert code == 130, (code, err)
            assert "closed" not in out and read(world.out).type == "KeyboardInterrupt"
    assert (world.out / "world" / "result.json").read_bytes() == saved and "stopped_by" not in json.loads(saved)


def test_the_world_puts_the_signals_back_as_they_were_however_it_ends(tmp_path, monkeypatch):
    """The world's `main` runs in other programs too, this one among them."""
    from rtb.trial.world import main

    def interrupted(self, *args, **kw):
        signal.raise_signal(signal.SIGTERM)

    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.chdir(tmp_path)
    serve = [str(FIXTURES / "f01.yaml"), *ALONE, "--run-dir", "out"]
    for args, code in ((serve, 0), ([*serve, "--wire", "robot=127.0.0.1"], 2)):
        assert main(args) == code and {number: signal.getsignal(number) for number in before} == before
    monkeypatch.setattr(KinematicPlant, "reset", interrupted)
    assert main(serve) == 130 and {number: signal.getsignal(number) for number in before} == before
