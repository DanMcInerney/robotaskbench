"""`rtb run` end to end (rtb/bench/run.py, queue.py, machine.py, wire.py, report.py): a bench file's trials played by
the machines that join its run, and its report. Stood in for: each trial's play (rtb/trial/play.py: a record made at
once), each host's SSH (its `rtb join` is a thread of this process, `Threads`), what a machine checks of its own setup
and images, and Docker's answers about a solver's image. The keeper is the test's own (tests/conftest.py's
`keeper_here`), and everything else is the run's: its socket, its lines, its queue, its folder and its report. Each
run takes about a second."""

from __future__ import annotations

import json
import os
import signal
import socket
import threading
import time
from pathlib import Path

import pytest

import rtb
from rtb.__main__ import main
from rtb.bench import machine as M
from rtb.bench import queue as Q
from rtb.bench import run as RUN
from rtb.bench import wire
from rtb.core import stopping
from rtb.keeper import client as keeper
from rtb.trial import play as P

HERE = socket.gethostname()  # the run's own machine, by the name it joins with
W01 = "tests/fixtures/w01.yaml"


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """The run's clocks at a test's pace, and nothing of the machine's own setup asked: every machine is fit, and no
    GPU of its is known to be too small for a camera (a test about that says how its GPU is)."""
    monkeypatch.setattr(wire, "RENEW_S", 0.1)
    monkeypatch.setattr(RUN, "LOOK_S", 0.05)
    monkeypatch.setattr(RUN, "SILENT_S", 0.5)
    monkeypatch.setattr(Q, "START_AGAIN_S", 0.1)
    from rtb.install import doctor
    from rtb.render import health
    from rtb.trial import trial as T

    monkeypatch.setattr(health, "gpu_state", lambda smi=0: None)
    monkeypatch.setattr(doctor, "built_images", lambda: set())
    monkeypatch.setattr(doctor, "ready", lambda built, robots, worlds=None: {robot: [] for robot in robots})
    monkeypatch.setattr(T, "build", lambda *a, **k: None)
    monkeypatch.delenv("RTB_HOSTS", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", "/nonexistent")  # no saved hosts: this machine alone unless --on


class Threads:
    """Each host's `rtb join` as a thread of this process, in SSH's place (`hosts.Ssh`): its `Machine` by its name,
    and what it said."""

    def __init__(self, said: list[str]):
        self.machines: dict[str, M.Machine] = {}
        self.said = said

    def ask(self, host, images):
        return {"arch": "arm64", "images": {image: f"sha256:{image}" for image in images}}

    def pull(self, host, image, remote_ref, *, tunnel_port=None):
        return None

    def join(self, host, address, run_id, log):
        machine = M.Machine(address, name=host.name, into=log.parent / f"{host.name}-playing",
                            say=lambda text: self.said.append(f"{host.name}: {text}"))
        self.machines[host.name] = machine
        thread = threading.Thread(target=machine.take, name=f"rtb-test-{host.name}", daemon=True)
        thread.start()
        return _Proc(thread, machine)


class _Proc:
    def __init__(self, thread: threading.Thread, machine: M.Machine):
        self.thread, self.machine = thread, machine

    def poll(self):
        return None if self.thread.is_alive() else 0

    def terminate(self):
        self.machine.leave()


@pytest.fixture
def hosts(monkeypatch):
    """The hosts' SSH stood in for (`Threads`), and every line the run and its machines said."""
    said: list[str] = []
    threads = Threads(said)
    monkeypatch.setattr(RUN, "Ssh", lambda: threads)
    threads.said = said
    return threads


def record(case, robot: str, seed: int, player, *, success: bool = True, usd: float | None = None,
           void: str | None = None) -> dict:
    """A trial's record as `play` makes one (rtb/trial/play.py): its result succeeded in 20 s and the seed's tenths,
    or failed, or is void for `void` (the machine's fault: rtb/core/voids.py)."""
    result = {"success": success, "time_to_success_s": 20.0 + seed / 10 if success else None,
              "score": {"value": 1.0 if success else 0.0}, "safety": {}, "first_motion_t": 0.5,
              "cost": {"usd": usd or 0.0, "source": "reported" if usd is not None else "none"}}
    if void:
        result["void"] = {"failure": void, "why": "the machine fell behind"}
    return {"config": {"name": P.player_name(player)}, "player": P.player_name(player), "case": Path(str(case)).stem,
            "robot": robot, "seed": seed, "valid": void is None, "notes": [], "metrics": {}, "result": result,
            "problems": [] if void is None else [f"the run is void: {void}"]}


class Plays:
    """Each trial's play stood in for (`play`, `play_match`): `how(call)` says how each ends, given the call's number
    from 0, the machine's folder's name and its arguments; every call is kept (`calls`: (machine, case, robot, seed))."""

    def __init__(self, monkeypatch, how=lambda n, where, case, robot, seed, player: record(case, robot, seed, player)):
        self.calls: list[tuple[str, str, str, int]] = []
        self.lock = threading.Lock()
        self.how = how
        monkeypatch.setattr(P, "play", self.play)
        monkeypatch.setattr(P, "play_match", self.play_match)

    def _where(self, folder: Path) -> str:
        return HERE if folder.parent.name == ".playing" else folder.parent.name.removesuffix("-playing")

    def play(self, case, robot, seed, player, out_dir, *, camera=None, run=None):
        out_dir = Path(out_dir)
        began(out_dir, run)
        with self.lock:
            n = len(self.calls)
            self.calls.append((self._where(out_dir), Path(str(case)).stem, robot, seed))
        made = self.how(n, self._where(out_dir), case, robot, seed, player)
        P.write_record(made, out_dir)
        return made

    def play_match(self, case, seed, players, out_dir, *, camera=None, run=None):
        began(Path(out_dir), run)
        with self.lock:
            self.calls.append((self._where(Path(out_dir)), Path(str(case)).stem, "match", seed))
        named = {side: P.player_name(p) for side, p in players.items()}
        made = {"match": True, "case": Path(str(case)).stem, "seed": seed, "valid": True, "problems": [], "notes": [],
                "sides": {side: {"player": name} for side, name in named.items()},
                "result": {"outcome": "draw", "decided_by": "no_success", "sides": {"a": {}, "b": {}}}}
        P.write_record(made, Path(out_dir))
        return made


def began(out_dir: Path, run: dict | None) -> None:
    """What a play writes in its trial's folder before its record (rtb/record): its `trial.json`, here the run's word
    for it alone, and the world's trace."""
    (out_dir / "world").mkdir(parents=True, exist_ok=True)
    (out_dir / "trial.json").write_text(json.dumps({"run": run}), encoding="utf-8")
    (out_dir / "world" / "trace.jsonl").write_text(json.dumps({"t": 0.0}) + "\n", encoding="utf-8")


def bench(*entries: dict, robots=("turtlebot3",), **more) -> dict:
    return {"name": "errands", "robots": list(robots), "trials": list(entries), **more}


def folders(out: Path) -> set[str]:
    return {p.name for p in out.iterdir() if p.is_dir() and p.name not in ("voids", "machines")}


def test_a_run_plays_every_trial_of_its_file_and_reports_it(monkeypatch, tmp_path, capsys):
    """`rtb run FILE --solver house` on this machine: each lone trial on each robot and seed, the N/A one planned and
    never played, a match in both orders. Each trial's folder holds what its play left, its `trial.json` with the run's
    word for the trial and its try, and the N/A one's record; run.json names the machine that played each; report.md
    is printed, and report.json, report.md, the JUnit file and run.json written. 3 of 4 lone trials succeeded, which
    meets a pass mark of 0.75: exit 0."""
    plays = Plays(monkeypatch, lambda n, where, case, robot, seed, player: record(
        case, robot, seed, player, success=(robot, seed) != ("turtlebot3", 1)))
    path = tmp_path / "errands.yaml"
    path.write_text(json.dumps(bench({"case": W01, "seeds": [0, 1]}, {"case": "h1-carry", "robots": ["turtlebot3"],
                                                                       "seeds": [0]},
                                     {"match": "hv-balloon", "seeds": [0]}, robots=["turtlebot3", "lekiwi"],
                                     pass_mark=0.75)), encoding="utf-8")
    out = tmp_path / "run"
    assert main(["run", str(path), "--solver", "house", "--out", str(out), "--junit", str(tmp_path / "j.xml")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("# errands\n\nPassed: 3 of 4 lone trials succeeded (1 N/A); the pass mark is 0.75")
    lone = [f"1-w01-{robot}-seed{seed}" for robot in ("turtlebot3", "lekiwi") for seed in (0, 1)]
    matches = [f"3-hv-balloon-seed0-{a}-vs-{b}" for a, b in (("solver", "house-reference"),
                                                              ("house-reference", "solver"))]
    na = ["2-h1-carry-turtlebot3-seed0"]  # it has no arm
    assert folders(out) == {*lone, *matches, *na}
    assert sorted(plays.calls) == sorted([(HERE, "w01", robot, seed) for robot in ("turtlebot3", "lekiwi")
                                          for seed in (0, 1)] + [(HERE, "hv-balloon", "match", 0)] * 2)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert (report["verdict"], report["code"], report["solver"]) == ("passed", 0, "house:reference")
    rows = {r["id"]: r for r in report["trials"]}
    assert rows["1-w01-turtlebot3-seed1"]["outcome"] == "failed" and rows["1-w01-lekiwi-seed1"]["time_s"] == 20.1
    assert {rows[t]["outcome"] for t in na} == {"n/a"} and {rows[t]["outcome"] for t in matches} == {"judged"}
    assert report["machines"]["by_machine"] == {HERE: {"trials": 6, "void_tries": 0}}
    ran = json.loads((out / "run.json").read_text(encoding="utf-8"))
    kept = out / "1-w01-lekiwi-seed0"
    said = json.loads((kept / "trial.json").read_text(encoding="utf-8"))["run"]
    assert said == {"id": ran["run"], "trial": "1-w01-lekiwi-seed0", "try": 1, "bench": ran["bench"]}, said
    assert (kept / "world" / "trace.jsonl").is_file() and (kept / "result.json").is_file()
    assert "carry" in json.loads((out / na[0] / "result.json").read_text(encoding="utf-8"))["result"]["reasons"][0]
    assert {t["state"] for t in ran["trials"]} == {"done"}
    assert {t["id"]: t.get("machine") for t in ran["trials"]}["1-w01-lekiwi-seed0"] == HERE
    assert ran["machines"] == {HERE: {"state": "left", "why": "it said bye"}}
    junit = (tmp_path / "j.xml").read_text(encoding="utf-8")
    assert 'tests="7"' in junit and 'failures="1"' in junit and 'errors="0"' in junit and 'skipped="1"' in junit
    assert not (out / ".playing").exists() and not list((out / "voids").iterdir())


def test_stop_on_void_reaches_remote_peer_before_either_record_exists(monkeypatch, tmp_path, hosts):
    """Two busy workers and an idle one. Neither solver exits voluntarily or returns a record."""
    from types import SimpleNamespace

    monkeypatch.setenv(keeper.MOST, "1")
    monkeypatch.setattr(wire, "RENEW_S", 5.)
    monkeypatch.setattr(RUN, "SILENT_S", 15.)
    idle = threading.Event()
    room = M.Machine._room

    def capacity(machine, waiting):
        if machine.name == "spare":
            idle.set()
            return {}, {}
        return room(machine, waiting)

    monkeypatch.setattr(M.Machine, "_room", capacity)
    both = threading.Barrier(2, timeout=10)
    cancelled = {}
    published = []
    out = tmp_path / "run"

    def play(case, robot, seed, player, out_dir, *, camera=None, run=None):
        began(out_dir, run)
        path = out_dir / "world" / "result.json"
        both.wait()
        if seed == 0:
            assert idle.wait(10)
            published.append(time.monotonic())
            path.write_text(json.dumps({"plant": {"camera": {
                "hz": 10, "seconds": [[0, 10, 7, 376], [1, 1, 1, 10]]}}}))

        def solver(ended):
            try:
                stopping.sleep(4)
            except stopping.Stopped:
                cancelled[seed] = time.monotonic()
                raise

        P._played(SimpleNamespace(over=path.exists, out_dir=out_dir), {"robot": solver})
        return record(case, robot, seed, player)

    monkeypatch.setattr(P, "play", play)
    ran = rtb.run(bench({"case": W01, "seeds": [0, 1, 2]}), solver="house",
                  on=["lab:co", "bay:co", "spare:co"], out=out, stop_on_void=True, say=hosts.said.append)
    assert ran.stopped and "camera_late" in ran.stopped, hosts.said
    assert set(cancelled) == {0, 1} and max(cancelled.values()) - published[0] < 2, hosts.said
    assert time.monotonic() - published[0] < 3, "an idle worker waited for the next five-second lease renewal"
    assert len(ran.records) == 2 and not list((out / "voids").iterdir())
    origin = out / "1-w01-turtlebot3-seed0"
    assert json.loads((origin / "world/result.json").read_text())["plant"]["camera"]["hz"] == 10
    assert json.loads((origin / "result.json").read_text())["result"]["void"]["failure"] == "camera_late"


def test_stop_on_void_respects_a_scored_failure_and_a_void_found_at_judging(monkeypatch, tmp_path):
    monkeypatch.setenv(keeper.MOST, "1")
    plays = Plays(monkeypatch, lambda n, where, case, robot, seed, player:
                  record(case, robot, seed, player, success=False, void="cut_missed" if n else None))
    ran = rtb.run(bench({"case": W01, "seeds": [0, 1, 2]}), solver="house", stop_on_void=True,
                  out=tmp_path / "run", say=lambda _: None)
    assert len(plays.calls) == 2 and "cut_missed" in ran.stopped
    assert any(t["outcome"] == "failed" for t in ran.trials)


def test_a_void_try_is_played_again_on_another_machine_and_kept_beside_the_record(monkeypatch, tmp_path, hosts):
    """Whichever machine plays the trial first, its try is void (the machine's fault, not the solver's): the run plays
    it again, on the other machine while there is one, and its report and run.json say the void try before it. The
    void try's folder is kept in voids/. Each host's `rtb join` is a thread here, its folder sent back on its own line
    as SSH would carry it."""
    both = threading.Event()
    said: list[str] = hosts.said

    def how(n, where, case, robot, seed, player):
        if n == 0:
            assert both.wait(10), said
            return record(case, robot, seed, player, void="world_lag")
        return record(case, robot, seed, player)

    plays = Plays(monkeypatch, how)

    def say(text: str) -> None:
        said.append(text)
        if sum(line.endswith(" joined") for line in said) >= 2:
            both.set()

    ran = rtb.run(bench({"case": W01, "seeds": [0]}), solver="house", on=["lab:co", "bay:co"],
                  out=tmp_path / "run", say=say)
    assert ran.code == 0 and ran.passed, said
    ((first, *_), (again, *_)) = plays.calls
    assert first != again and {first, again} == {"lab", "bay"}
    (row,) = ran.trials
    assert row["outcome"] == "passed" and row["why"] == "succeeded in 20.0 s, score 1.0000 (after 1 void try)"
    assert json.loads((tmp_path / "run" / row["id"] / "trial.json").read_text(encoding="utf-8"))["run"]["try"] == 2
    (said,) = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))["trials"]
    assert (said["machine"], [t["machine"] for t in said["void_tries"]]) == (again, [first]), said
    (void,) = (tmp_path / "run" / "voids").iterdir()
    assert void.name == "1-w01-turtlebot3-seed0.try1" and (void / "world" / "trace.jsonl").is_file()
    assert json.loads((void / "trial.json").read_text(encoding="utf-8"))["run"]["try"] == 1
    first_try = json.loads((void / "result.json").read_text(encoding="utf-8"))
    assert first_try["result"]["void"]["failure"] == "world_lag"
    final = json.loads((tmp_path / "run" / row["id"] / "result.json").read_text(encoding="utf-8"))
    assert final["attempt_id"] != first_try["attempt_id"] == final["void_tries"][0]["attempt_id"]
    assert ran.report()["machines"]["by_machine"] == {first: {"trials": 0, "void_tries": 1},
                                                      again: {"trials": 1, "void_tries": 0}}


@pytest.mark.parametrize("lost", ["its line closed", "it fell silent"])
def test_a_machine_lost_mid_run_loses_no_trial(monkeypatch, tmp_path, hosts, lost):
    """A machine whose line closes (its `rtb join` killed, its SSH gone) or that says nothing for the lease's length
    (stopped, its machine asleep) mid-trial: the run takes its trials back as void tries and plays them on the other
    machine, and the report has every trial. The lost machine stops its trial once it finds the run gone (a silent
    one, once it wakes), and the record it gives then is not the run's: it is kept in voids/, as late. Two trials, one
    at a time on each machine."""
    monkeypatch.setenv(keeper.MOST, "1")
    monkeypatch.setattr(Q, "LEASE_S", 1.0)
    monkeypatch.setattr(RUN, "LEASE_S", 1.0)
    started, wake = threading.Event(), threading.Event()

    def how(n, where, case, robot, seed, player):
        if n == 0:  # the lost machine's trial: until its stop, which its machine asks once the run is gone
            started.set()
            while True:
                stopping.sleep(0.05)
        return record(case, robot, seed, player)

    plays = Plays(monkeypatch, how)
    errand = bench({"case": W01, "seeds": [0, 1]})
    result: dict = {}
    runner = threading.Thread(target=lambda: result.update(ran=rtb.run(
        errand, solver="house", on=["lab:co", "bay:co"], out=tmp_path / "run", say=hosts.said.append)))
    runner.start()
    assert started.wait(10), hosts.said
    gone = plays.calls[0][0]
    machine = hosts.machines[gone]
    if lost == "its line closed":
        machine.line.sock.shutdown(socket.SHUT_RDWR)
    else:  # it says nothing more until the run has given its trial to the other machine
        talk = machine._say
        monkeypatch.setattr(machine, "_say", lambda message: wake.wait(30) and talk(message))
    deadline = time.monotonic() + 20
    while not any(line.startswith(f"{gone} left: ") for line in hosts.said) and time.monotonic() < deadline:
        time.sleep(0.05)
    wake.set()  # a silent machine wakes once the run has taken its trial back
    runner.join(30)
    ran = result["ran"]
    assert ran.code == 0 and [r["outcome"] for r in ran.trials] == ["passed", "passed"], hosts.said
    other = ({"lab", "bay"} - {gone}).pop()
    assert ran.report()["machines"]["by_machine"][other] == {"trials": 2, "void_tries": 0}
    why = {"its line closed": "its line closed (Closed)",
           "it fell silent": "it said nothing for 1 s: its trials were taken back"}[lost]
    assert f"{gone} left: {why}" in hosts.said
    assert ran.report()["machines"]["by_machine"][gone] == {"trials": 0, "void_tries": 1, "left": why}
    late = f"1-w01-turtlebot3-seed{plays.calls[0][3]}"
    voids = [p.name for p in (tmp_path / "run" / "voids").iterdir()]
    if lost == "its line closed":  # it gives the record of the trial it stopped, which the run keeps aside
        assert voids == [f"{late}.try1-late"], hosts.said
        assert (f"{gone}: {late}: the run did not keep its record: its lease had run out: the run gave it to another "
                "machine") in hosts.said
    else:  # told it is gone as it wakes, it gives none
        assert voids == [] and f"{gone}: the run counts {gone} gone (it left the run: {why}): every trial here is " \
            "stopped" in hosts.said, hosts.said


def test_a_keeper_slower_to_answer_than_a_lease_costs_its_machine_none_of_its_trials(monkeypatch, tmp_path):
    """A machine says it is alive every RENEW_S while it asks its keeper for room (rtb/bench/machine.py's `_room`), so
    a keeper slower to answer than a lease's length costs it none of the trials it holds. Until 2 December 2026 its
    leases were renewed only between its asks, and one slow ask lost every trial it held and, alone, the run."""
    monkeypatch.setenv(keeper.MOST, "1")  # one trial at a time: the second is asked for while the first runs
    monkeypatch.setattr(Q, "LEASE_S", 1.0)
    monkeypatch.setattr(RUN, "LEASE_S", 1.0)
    holds, answered, asks = keeper.holds, threading.Event(), []

    def slow_once(ask, beside=(), most=256):
        asks.append(ask)
        if len(asks) == 2:  # the first ask with a trial held: longer than its lease
            time.sleep(1.5)
            answered.set()
        return holds(ask, beside=beside, most=most)

    def how(n, where, case, robot, seed, player):
        if n == 0:  # the first trial runs until the slow ask is answered
            answered.wait(10)
        return record(case, robot, seed, player)

    monkeypatch.setattr(keeper, "holds", slow_once)
    Plays(monkeypatch, how)
    said: list[str] = []
    ran = rtb.run(bench({"case": W01, "seeds": [0, 1]}), solver="house", out=tmp_path / "run", say=said.append)
    assert answered.is_set() and ran.code == 0 and [r["outcome"] for r in ran.trials] == ["passed", "passed"], said
    assert ran.report()["machines"]["by_machine"][HERE] == {"trials": 2, "void_tries": 0}, said


def test_a_queue_refuses_two_trials_of_one_id():
    """Its states are by trial id: two trials of one id would be one state, played once and counted twice. A bench
    file cannot plan them (a robot named twice is refused, tests/test_command_line.py), and no caller can."""
    from rtb.bench import bench as B

    (one,) = B.plan(B.of(bench({"case": W01, "seeds": [0]})))
    with pytest.raises(ValueError, match=f"^trials planned twice under one id: {one.id}$"):
        Q.Queue([one, one])


def test_a_trial_whose_record_never_came_is_played_again_and_the_run_ends(monkeypatch, tmp_path):
    """A machine whose give of a trial fails (the run's socket gone for a moment, a folder too slow to send) plays it
    no more and says so on its next word: the run takes it as a void try and plays it again, where until 1 December
    2026 its lease was renewed by every word the machine said and the run never ended."""
    gave = M.Machine._give
    failed: list[str] = []

    def give_once(self, playing, record):
        if not failed:
            failed.append(playing.trial.id)
            raise OSError("the run's socket is gone for a moment")
        return gave(self, playing, record)

    monkeypatch.setattr(M.Machine, "_give", give_once)
    Plays(monkeypatch)
    said: list[str] = []
    result: dict = {}
    runner = threading.Thread(target=lambda: result.update(ran=rtb.run(
        bench({"case": W01, "seeds": [0]}), solver="house", out=tmp_path / "run", say=said.append)), daemon=True)
    runner.start()
    runner.join(30)
    assert "ran" in result, said  # it ended
    ran = result["ran"]
    assert ran.code == 0 and [r["outcome"] for r in ran.trials] == ["passed"], said
    assert f"{failed[0]}: {HERE} plays it no more and gave no record: it is played again" in said, said
    assert ran.report()["machines"]["by_machine"][HERE] == {"trials": 1, "void_tries": 1}


def test_hosts_are_named_in_rtb_hosts_or_a_file_of_them_and_a_wrong_one_is_refused_before_anything_runs(
        monkeypatch, tmp_path, hosts, capsys):
    """RTB_HOSTS holds hosts (NAME:CHECKOUT), or the path of a file of them, a line each, `#` a comment's start. A host
    with no checkout, one named twice, and a name SSH would take for its own option are refused, exit 2, with nothing
    played."""
    plays = Plays(monkeypatch)
    path = tmp_path / "b.yaml"
    path.write_text(json.dumps(bench({"case": W01, "seeds": [0]})), encoding="utf-8")
    for given, why in (("lab", "RTB_HOSTS names no host (`here` or NAME:CHECKOUT) and no file that can be read"),
                       ("lab:co,lab:co", "a host is named once: lab, lab"),
                       ("-oProxyCommand=touch:co", "a host is `here`, or NAME:CHECKOUT")):
        monkeypatch.setenv("RTB_HOSTS", given)
        assert main(["run", str(path), "--solver", "house", "--out", str(tmp_path / "no")]) == 2
        assert why in capsys.readouterr().err, given
    assert plays.calls == [] and not (tmp_path / "no").exists()
    listed = tmp_path / "hosts"
    listed.write_text("# the lab's two machines\nlab:co   # its checkout\nbay:co\n", encoding="utf-8")
    monkeypatch.setenv("RTB_HOSTS", str(listed))
    other = threading.Event()

    def how(n, where, case, robot, seed, player):  # each machine one trial: the first waits for the other's
        if n == 0:
            assert other.wait(10), "the other machine took no trial"
        else:
            other.set()
        return record(case, robot, seed, player)

    Plays(monkeypatch, how)
    monkeypatch.setenv(keeper.MOST, "1")  # one at a time: a machine playing one takes no second
    ran = rtb.run(bench({"case": W01, "seeds": [0, 1]}), solver="house", out=tmp_path / "run", say=hosts.said.append)
    assert ran.code == 0 and set(ran.report()["machines"]["by_machine"]) == {"lab", "bay"}, hosts.said


def test_a_machine_whose_checkout_holds_other_code_or_lacks_a_robot_is_refused_and_the_run_goes_on(
        monkeypatch, tmp_path, hosts):
    """lab's tree is not the run's, and bay lacks LeKiwi's setup: the run refuses the one and the other says it is
    unfit, each with why, and this machine plays every trial."""
    from rtb.install import doctor

    real = M.tree_fingerprint
    monkeypatch.setattr(M, "tree_fingerprint", lambda: "lab's" if threading.current_thread().name == "rtb-test-lab"
                        else real())
    monkeypatch.setattr(doctor, "ready", lambda built, robots, worlds=None: {
        robot: ["its servos' calibration"] if threading.current_thread().name == "rtb-test-bay" and robot == "lekiwi"
        else [] for robot in robots})
    Plays(monkeypatch)
    ran = rtb.run(bench({"case": W01, "seeds": [0]}, robots=("turtlebot3", "lekiwi")), solver="house",
                  on=["here", "lab:co", "bay:co"], out=tmp_path / "run", say=hosts.said.append)
    assert ran.code == 0 and ran.report()["machines"]["by_machine"][HERE]["trials"] == 2, hosts.said
    assert any(line.startswith("lab: the run refused lab: its checkout holds other code (lab's) than the run's")
               for line in hosts.said), hosts.said
    assert ("bay cannot take this run's trials: lekiwi lacks its servos' calibration: `rtb setup --robot lekiwi` here "
            "gets it") in hosts.said
    assert "lab" not in ran.report()["machines"]["by_machine"]


def test_a_kind_of_trial_no_machine_could_ever_hold_is_skipped_with_why_and_judged_by_no_one(monkeypatch, tmp_path):
    """This machine's keeper says it could never hold LeKiwi's trial: those are skipped, with why, the TurtleBot3's
    played, and the run has no verdict (exit 2): a trial it could not judge is no failure of the solver's."""
    holds = keeper.holds
    monkeypatch.setattr(keeper, "holds", lambda ask, beside=(), most=256: {
        "count": 0, "trials": 0, "why": None, "never": "it needs 300 GB of memory"} if "lekiwi" in ask.kind
        else holds(ask, beside, most))
    plays = Plays(monkeypatch)
    said: list[str] = []
    ran = rtb.run(bench({"case": W01, "seeds": [0]}, robots=("turtlebot3", "lekiwi")), solver="house",
                  out=tmp_path / "run", say=said.append)
    assert ran.code == 2 and ran.passed is None and [c[2] for c in plays.calls] == ["turtlebot3"], said
    skipped = {r["id"]: r for r in ran.trials}["1-w01-lekiwi-seed0"]
    assert skipped["outcome"] == "not judged"
    assert skipped["why"] == f"skipped: no machine of the run could ever hold it ({HERE}: it needs 300 GB of memory)"


def test_a_camera_trial_every_gpu_here_is_too_small_to_draw_is_one_the_machine_could_never_hold(monkeypatch, tmp_path):
    """A machine whose one GPU has less memory in all than a renderer needs free (rtb/render/health.py's `too_small`)
    names the camera trials' kind as one it could never hold, and asks its keeper nothing of them: the run gives them
    to a machine that can draw them, or, where none can, skips them with why. Until 2 December 2026 each was leased to
    it and refused as it started, not judged, and a machine whose trials ended so at once took the most of them."""
    from rtb.hosts import gpus
    from rtb.render import health

    small = gpus.Gpu(0, "nvidia", "a 4 GB card", "nvidia", ("/dev/dri/card1", "/dev/dri/renderD128"), 3.8, smi=0)
    monkeypatch.setattr(gpus, "_FOUND", [small])
    monkeypatch.delenv(gpus.SETTING, raising=False)  # auto: a camera draws on the GPU
    monkeypatch.setattr(health, "gpu_state", lambda smi=0: {"temp_c": 40.0, "free_mb": 3700.0, "used_mb": 196.0,
                                                            "util": 0.0})
    holds, asked = keeper.holds, []
    monkeypatch.setattr(keeper, "holds", lambda ask, beside=(), most=256: asked.append(ask.devices)
                        or holds(ask, beside, most))
    plays = Plays(monkeypatch)
    said: list[str] = []
    ran = rtb.run(bench({"case": W01, "seeds": [0]}), solver="house", out=tmp_path / "run", say=said.append)
    assert ran.code == 2 and plays.calls == [] and asked == [], (said, asked)
    skipped = ran.trials[0]
    why = (f"skipped: no machine of the run could ever hold it ({HERE}: gpu:0: the GPU has 3896 MB in all, under the "
           "4000 MB a renderer needs free there (RTB_GPU_MIN_FREE_MB)")
    assert skipped["outcome"] == "not judged" and skipped["why"].startswith(why), skipped


def test_a_first_ctrl_c_drains_the_run_and_a_second_stops_what_is_under_way(monkeypatch, tmp_path):
    """Three trials, one at a time. The first ends after a Ctrl-C: nothing more starts, the third is skipped, the
    first's record is kept. With a second Ctrl-C the trial under way is stopped, its record saying so. Each run exits
    130."""
    monkeypatch.setenv(keeper.MOST, "1")
    for presses in (1, 2):
        def how(n, where, case, robot, seed, player, presses=presses):
            if n == 0:
                for _ in range(presses):
                    os.kill(os.getpid(), signal.SIGINT)
                    time.sleep(0.3)  # the handler runs in the main thread, which waits on the run
                if presses == 2:
                    while True:
                        stopping.sleep(0.05)
            return record(case, robot, seed, player)

        Plays(monkeypatch, how)
        said: list[str] = []
        ran = rtb.run(bench({"case": W01, "seeds": [0, 1, 2]}), solver="house", out=tmp_path / f"run{presses}",
                      say=said.append)
        rows = {r["id"]: r for r in ran.trials}
        assert ran.code == 130, said
        first = rows["1-w01-turtlebot3-seed0"]
        if presses == 1:
            assert first["outcome"] == "passed"
        else:
            assert first["outcome"] == "not judged" and "it was stopped" in first["why"], first
        assert [r["outcome"] for r in ran.trials[1:]] == ["not judged"] * 2
        assert all(r["why"].startswith("skipped: ") and "Ctrl-C" in r["why"] for r in ran.trials[1:]), ran.trials


def test_a_runs_budget_drains_it_and_a_solvers_secret_is_kept_by_its_name_alone(monkeypatch, tmp_path, hosts):
    """A solver in a box (its image stood in for) reports $0.03 a try, one at a time, and its first try is void: what
    a void try spent counts as any try's, so once $0.05 is spent, after two tries, the run drains, and the rest are
    skipped with why. The solver's secret is told the machines, and named in run.json: its value is in no file of the
    run."""
    from rtb.bench import hosts as H

    monkeypatch.setenv(keeper.MOST, "1")
    monkeypatch.setattr(RUN, "image_ids", lambda images: {image: f"sha256:{image}" for image in images})
    monkeypatch.setenv("RTB_TEST_KEY", "hush-it-is-secret")
    monkeypatch.setattr(H, "image_ids", lambda images: {image: f"sha256:{image}" for image in images})
    plays = Plays(monkeypatch, lambda n, where, case, robot, seed, player: record(
        case, robot, seed, player, usd=0.03, void="world_lag" if n == 0 else None))
    solver = {"image": "my-solver", "command": "go", "secrets": ["RTB_TEST_KEY"]}
    out = tmp_path / "run"
    ran = rtb.run(bench({"case": W01, "seeds": [0, 1, 2, 3]}, solver=solver, budget_usd=0.05), out=out,
                  say=hosts.said.append)
    outcomes = [r["outcome"] for r in ran.trials]
    assert len(plays.calls) == 2 and outcomes.count("passed") == 1 and outcomes.count("not judged") == 3, outcomes
    assert "skipped: its budget of $0.05 is spent ($0.06 reported)" in [r["why"] for r in ran.trials]
    assert ran.code == 2 and ran.report()["spent_usd"] == 0.06  # the void try's $0.03 is in its trial's row
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["secrets"] == ["RTB_TEST_KEY"]
    assert not [p for p in out.rglob("*") if p.is_file() and b"hush-it-is-secret" in p.read_bytes()]


def test_a_try_that_voids_once_the_run_has_drained_is_not_played_again_and_the_run_ends(monkeypatch, tmp_path):
    """Two of a solver's trials at once: what the first spent drains the run, and the second's try, under way, then
    voids (the machine's fault). Nothing more is leased, so it is not played again: its void try is its record, saying
    why, and the run ends, where until 1 December 2026 the trial waited for ever for a lease that never came."""
    from rtb.bench import hosts as H

    monkeypatch.setenv(keeper.MOST, "2")
    for module in (RUN, H):
        monkeypatch.setattr(module, "image_ids", lambda images: {image: f"sha256:{image}" for image in images})
    drained = threading.Event()
    said: list[str] = []

    def how(n, where, case, robot, seed, player):
        if seed == 0:
            return record(case, robot, seed, player, usd=0.1)
        assert drained.wait(10), said
        return record(case, robot, seed, player, usd=0.01, void="world_lag")

    def say(text: str) -> None:
        said.append(text)
        if text.startswith("the run drains"):
            drained.set()

    plays = Plays(monkeypatch, how)
    result: dict = {}
    runner = threading.Thread(target=lambda: result.update(ran=rtb.run(
        bench({"case": W01, "seeds": [0, 1]}, solver={"image": "my-solver", "command": "go"}, budget_usd=0.05),
        out=tmp_path / "run", say=say)), daemon=True)
    runner.start()
    runner.join(30)
    assert "ran" in result, said  # it ended
    ran = result["ran"]
    assert len(plays.calls) == 2 and [r["outcome"] for r in ran.trials] == ["passed", "not judged"], said
    assert ran.code == 2 and ran.report()["spent_usd"] == 0.11, said
    assert "; void, and not run again: its budget of $0.05 is spent" in ran.trials[1]["why"], ran.trials[1]


def test_check_play_has_the_house_play_every_trial_and_names_any_it_did_not_do(monkeypatch, tmp_path, capsys):
    """`rtb check FILE --play`: the house plays each trial as `rtb run` plays it, and a lone trial it did not do is
    named, a task its robot may not be able to do: exit 1. So is one it did whose goal held as it was given, which is
    no task (it judges no robot). A Ctrl-C drains it as it drains a run: exit 130."""
    monkeypatch.setenv(keeper.MOST, "1")
    path = tmp_path / "errands.yaml"
    path.write_text(json.dumps(bench({"case": W01, "seeds": [0, 1]})), encoding="utf-8")
    Plays(monkeypatch, lambda n, where, case, robot, seed, player: record(case, robot, seed, player,
                                                                         success=seed != 1))
    assert main(["check", str(path), "--play", "--out", str(tmp_path / "run")]) == 1
    printed = capsys.readouterr().out
    assert "the house did not do: 1-w01-turtlebot3-seed1 (failed: it did not succeed" in printed, printed

    def done_as_given(n, where, case, robot, seed, player):
        done = record(case, robot, seed, player)
        done["result"]["held_when_given"] = seed == 1
        return done

    Plays(monkeypatch, done_as_given)
    assert main(["check", str(path), "--play", "--out", str(tmp_path / "given")]) == 1
    printed = capsys.readouterr().out
    assert "the house did every trial" in printed, printed
    assert "no task, its goal held as it was given: 1-w01-turtlebot3-seed1 (seed 1, task 1)" in printed, printed

    def how(n, where, case, robot, seed, player):
        if n == 0:
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.3)  # the handler runs in the main thread, which waits on the run
        return record(case, robot, seed, player)

    Plays(monkeypatch, how)
    assert main(["check", str(path), "--play", "--out", str(tmp_path / "run2")]) == 130


@pytest.mark.parametrize("spare", [True, False])
def test_worker_leaves_a_cold_scene_unleased_and_can_still_take_compatible_work(monkeypatch, tmp_path, spare):
    from rtb.bench import bench as B
    from rtb.render import start

    (trial,) = B.plan(B.of(bench({"case": W01, "seeds": [0]})))
    worker = M.Machine(tmp_path)
    preloads = []
    monkeypatch.setattr(keeper, "status", lambda: {"trials": []})
    monkeypatch.setattr(start, "preload", lambda *args: preloads.append(args))
    worker.drawn[("gpu:0",)] = None

    def holds(ask, beside, most):
        assert not beside
        if ask.kind == "cold":
            return {"count": 0, "never": None, "scene_wait": "gpu:0", "can_preload": spare}
        return {"count": 1, "never": None}

    monkeypatch.setattr(keeper, "holds", holds)
    waiting = []
    for kind in ("cold", "ready"):
        worker.asks[kind] = keeper.Ask(kind, keeper.Use(1, 1, 1), devices=("gpu:0",), gl_scene=kind + "@4")
        waiting.append({"kind": kind, "trial": trial.said(), "count": 1})
    assert worker._room(waiting) == ({"ready": 1}, {})
    assert preloads == ([("gpu:0", "cold@4", 0)] if spare else [])


def test_worker_starts_the_layout_before_the_place_even_when_the_place_is_listed_first(monkeypatch, tmp_path):
    from rtb.bench import bench as B
    from rtb.keeper import room

    (trial,) = B.plan(B.of(bench({"case": W01, "seeds": [0]})))
    worker = M.Machine(tmp_path)
    monkeypatch.setattr(keeper, "status", lambda: {"trials": []})
    worker.drawn[("gpu:0",)] = None

    def holds(ask, beside, most):
        def placed(a):
            return room.Ask(a.kind, a.use, device="gpu:0", gl_scene=a.gl_scene)
        reserved = [room.Held(placed(a), waiting=bool(a.gl_scene)) for a in beside]
        reason = room.scene_wait(placed(ask), [*admitted, *reserved])
        if reason:
            return {"count": 0, "never": None, "scene_wait": "gpu:0", "can_preload": False}
        return {"count": 1, "never": None}

    monkeypatch.setattr(keeper, "holds", holds)
    waiting = []
    for kind, scene in (("place", None), ("first", "house@4"), ("second", "office@4")):
        worker.asks[kind] = keeper.Ask(kind, keeper.Use(1, 1, 1), devices=("gpu:0",), gl_scene=scene)
        waiting.append({"kind": kind, "trial": trial.said(), "count": 1})
    admitted = []
    assert worker._room(waiting) == ({"first": 1}, {})
    admitted.append(room.Held(room.Ask("first", keeper.Use(1, 1, 1), device="gpu:0", gl_scene="house@4")))
    assert worker._room([waiting[0], waiting[2]]) == ({"place": 1}, {})


@pytest.mark.contract
def test_worker_packs_warm_worlds_first_and_sends_world_affinity_lease_hints(monkeypatch, tmp_path):
    """Under GPU Filament (`gl_scene=None`), `Machine._room` evaluates and packs waiting trials whose world is
    active locally or recently run (without probing `rtb-render`), while preserving classic `gl_scene` priority
    and propagating warm-world hints to `_warm_kinds`."""
    import time

    from rtb.bench import bench as B
    from rtb.render import start

    (trial,) = B.plan(B.of(bench({"case": W01, "seeds": [0]})))
    worker = M.Machine(tmp_path)
    monkeypatch.setattr(keeper, "status", lambda: {"trials": [{"owner": "run/t-live"}]})
    monkeypatch.setattr(start, "status", lambda *a, **kw: pytest.fail("Machine._room must not probe rtb-render"))
    worker.drawn[("gpu:0",)] = None

    # Mark "house" active locally and "dining_desk" recently finished (plus an expired world that must be pruned)
    now = time.monotonic()
    worker.running["t-live"] = M._Playing(
        trial, 1, tmp_path, "run/t-live", keeper.Ask("live_house", keeper.Use(1, 1, 1), world="house"),
    )
    worker._recent_worlds["dining_desk"] = now - 10.0
    worker._recent_worlds["stale_city"] = now - M.RECENT_WORLD_S - 5.0

    order: list[str] = []

    def holds(ask, beside, most):
        order.append(ask.kind)
        return {"count": 1 if not beside else 0, "never": None}

    monkeypatch.setattr(keeper, "holds", holds)
    waiting = []
    for kind, world, scene in (
        ("cold_office", "office", None),
        ("warm_house", "house", None),
        ("warm_desk", "dining_desk", None),
        ("classic_depot", "depot", "depot@4"),
    ):
        worker.asks[kind] = keeper.Ask(kind, keeper.Use(1, 1, 1), devices=("gpu:0",), gl_scene=scene, world=world)
        waiting.append({"kind": kind, "trial": trial.said(), "count": 1})

    # Classic GL scene still evaluated first, then warm Filament worlds (plan order), then cold Filament world
    want, never = worker._room(waiting)
    assert never == {}
    assert "stale_city" not in worker._recent_worlds
    assert order == ["classic_depot", "warm_house", "warm_desk", "cold_office"]
    assert want == {"classic_depot": 1}

    # Without classic GL, warm worlds pack ahead of cold worlds and `_warm_kinds` advertises them
    order.clear()
    filament_waiting = waiting[:3]
    want2, _ = worker._room(filament_waiting)
    assert order == ["warm_house", "warm_desk", "cold_office"]
    assert want2 == {"warm_house": 1}
    assert worker._warm_kinds(filament_waiting) == ["warm_house", "warm_desk"]
