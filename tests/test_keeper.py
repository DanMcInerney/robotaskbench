"""The keeper (rtb/keeper): room by what trials were measured to use, placing, a trial's line and what its end
teaches, through the keeper's own wire, on a machine of the test's making. No Docker and no container: what removes
a trial's things, and what the machine is, are given to the keeper here as they are given to it in its container
(rtb/keeper/__main__.py), so what is tested is everything between a trial's owner and those.

The machine is a DGX Spark's shape: ten fast cores, ten slow, two of the slow taking the GPU's interrupts.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from rtb.hosts.room import NoAnswer
from rtb.keeper import client
from rtb.keeper import kinds as kinds_file
from rtb.keeper import placing, room, target, wire
from rtb.keeper.keeper import Keeper
from rtb.keeper.room import Machine, Use
from rtb.keeper.serve import Server

FAST, SLOW, INTERRUPTS = (5, 6, 7, 8, 9, 15, 16, 17, 18, 19), (0, 1, 2, 3, 4, 10, 11, 12, 13, 14), (0, 12)
CORES = tuple([placing.Core((cpu,), 0) for cpu in FAST] + [placing.Core((cpu,), 1, cpu in INTERRUPTS) for cpu in SLOW])
CAMERA = {"world_cpus": 0.41, "robot_cpus": 0.07, "memory_gb": 1.8}  # a camera trial, as one was measured
BOX = {"cpus": 1.0, "memory_gb": 2.0}


class Machined:
    """A keeper on a machine of 20 CPUs and 122 GB with `free_gb` free, its door open in `folder`: `removed` is
    every trial whose things it was asked to remove, in order. Not `looked`, its door opens before its first look at
    the machine, as a keeper's does in its container, and the test makes that look (`look`)."""

    def __init__(self, folder: Path, free_gb: float = 110.0, looked: bool = True):
        self.folder, self.removed, self.free_gb = folder, [], free_gb
        self.kinds = kinds_file.Kinds(folder)
        self.keeper = Keeper(self.kinds)
        if looked:
            self.look()
        self.server = Server(self.keeper, folder, self._remove, self.kinds.use_of)

    def look(self) -> None:
        self.keeper.look(Machine(CORES, 0.2, 122.0, self.free_gb, 800.0))

    def _remove(self, trial: str, only: list[str] | None = None) -> tuple[list[str], list[str]]:
        self.removed.append(trial if only is None else (trial, tuple(only)))
        return list(only) if only is not None else [f"rtb-world-{trial}"], []

    def ask(self, what: dict) -> dict:
        line = wire.connect(self.folder / wire.SOCKET)
        try:
            line.send(what)
            return line.receive(5.0)
        finally:
            line.close()

    def trial(self, ident: str, kind: str = "camera", use: dict | None = CAMERA, boxes=(BOX,)) -> wire.Line:
        line = wire.connect(self.folder / wire.SOCKET)
        line.send({"op": "trial", "id": ident, "kind": kind, "use": use, "boxes": list(boxes), "devices": ["gpu:0"]})
        return line

    def states(self) -> dict[str, str]:
        return {t["id"]: t["state"] for t in self.ask({"op": "status"})["trials"]}


@pytest.fixture
def machine(tmp_path):
    made = Machined(tmp_path)
    yield made
    made.server.close()


def said(line: wire.Line, message: dict | None = None, wait_s: float = 5.0) -> dict:
    if message is not None:
        line.send(message)
    return line.receive(wait_s)


def lived(line: wire.Line, what: str = "counted") -> None:
    """A trial with room, taken through its life to its removal."""
    assert "room" in said(line)
    assert said(line, {"say": "boot"}) == {"boot": True}
    assert said(line, {"say": "up"}) == {"up": True}
    assert said(line, {"say": "ended", "what": what}) == {"ended": True}
    assert "removed" in said(line, {"say": "remove"})


def test_trials_have_room_by_what_their_kind_uses_and_the_rest_wait_their_turn_and_say_why(machine):
    """Eleven camera trials ask at once, each with a solver guaranteed one CPU. Nine have room: their boxes' nine
    CPUs and their robots' use take ten of the eighteen CPUs that no GPU's interrupt comes in on, and the worlds share
    the other eight, the fastest. The tenth waits, and says what for, and the keeper would take no other meanwhile,
    however small: it would stand behind the tenth. When one that has room is removed, the one that asked first of
    those waiting has it; the other still waits."""
    lines = {n: machine.trial(f"t{n}") for n in range(9)}
    for line in lines.values():
        assert "room" in said(line)
    sets = machine.ask({"op": "status"})["layout"]
    assert set(sets["worlds"]) <= set(FAST) and len(sets["worlds"]) == 8 and len(sets["rest"]) == 10
    assert not set(INTERRUPTS) & {*sets["worlds"], *sets["rest"]} and sets["interrupts"] == list(INTERRUPTS)
    tenth = machine.trial("t9")
    why = said(tenth)["waits"]
    assert "the worlds would use 4.10 CPUs at their busiest and share 7" in why, why
    small = {"op": "holds", "kind": "small", "use": {"world_cpus": 0.01, "robot_cpus": 0.0, "memory_gb": 0.1}}
    assert machine.ask(small)["holds"]["count"] == 0, "one more stands behind the tenth, which has its room first"
    eleventh = machine.trial("t10")
    assert "waits" in said(eleventh)
    assert said(lines[0], {"say": "remove"})["removed"] == ["rtb-world-t0"]
    assert "room" in said(tenth)
    time.sleep(0.3)
    assert machine.states()["t10"] == "Waiting", "the one that asked later still waits"


def test_a_trial_whose_owner_goes_is_removed_whatever_it_was_doing_and_its_room_is_free(machine):
    """An owner that dies, or is stopped, closes its line and removes nothing. The keeper removes what its trial
    made: one that was up, one that had room and had started nothing, and one that only waited, which had made
    nothing and leaves the order."""
    lines = {n: machine.trial(f"t{n}") for n in range(9)}
    for line in lines.values():
        assert "room" in said(line)
    assert said(lines[0], {"say": "boot"}) == {"boot": True} and said(lines[0], {"say": "up"}) == {"up": True}
    waiting = machine.trial("late")
    assert "waits" in said(waiting)
    lines[0].close()
    lines[1].close()
    assert "room" in said(waiting)
    waiting.close()
    # Each connection has its own cleanup thread. Either t0 or t1 can free the slot for late.
    until(lambda: {"late", "t0", "t1"}.isdisjoint(machine.states()))
    assert sorted(machine.removed) == ["late", "t0", "t1"], machine.removed
    assert sorted(machine.states()) == [f"t{n}" for n in range(2, 9)]


def test_a_kind_never_seen_is_counted_at_the_most_it_can_use_until_its_first_trial_is_measured(machine):
    """A robot nobody has run here: its owner says the most a trial of it can use (its board's two CPUs, a whole CPU
    for its world), and three have room. Once one has run and counted, having used a third of a CPU, its kind is
    counted at that, the keeper's file keeps it, and the machine holds eleven."""
    board = {"world_cpus": 1.25, "robot_cpus": 2.0, "memory_gb": 7.2, "boot_cpus": 2.0}
    asked = {"op": "holds", "kind": "new robot", "use": board, "boxes": [BOX]}
    assert machine.ask(asked)["holds"]["count"] == 3 and machine.ask(asked)["holds"]["trials"] == 0
    line = machine.trial("first", kind="new robot", use=board)
    assert "room" in said(line) and said(line, {"say": "boot"}) == {"boot": True}
    machine.keeper.measured("first", world_cpus=1.1, robot_cpus=0.6, memory_gb=1.5, taken_gb=1.5)  # its boot
    assert said(line, {"say": "up"}) == {"up": True}
    machine.keeper.measured("first", world_cpus=0.28, robot_cpus=0.05, memory_gb=1.6, taken_gb=1.7)
    assert said(line, {"say": "ended", "what": "counted"}) == {"ended": True}
    assert "removed" in said(line, {"say": "remove"})
    known = machine.ask({**asked, "use": None})["holds"]
    assert known["trials"] == 1 and known["count"] == 11, known
    kept = kinds_file.Kinds(machine.folder).use("new robot")
    assert (kept.world_cpus, kept.robot_cpus, kept.memory_gb) == (0.28, 0.05, 1.6) and kept.boot_cpus == pytest.approx(1.7)


def test_kinds_never_seen_fit_whole_beside_each_other_and_only_measured_use_is_held_to_the_target(machine):
    """Robots of four CPUs each that nobody has run here: three start together on a machine of twenty, each counted
    at the most it may use, which fits whole (their computers' twelve CPUs on the rest, their worlds on the other
    six), and is not held to the half of the machine that measured use may fill, under which the second would
    wait. A fourth leaves the worlds no cores. Where other programs use twelve CPUs the second waits: what is left
    would not hold both whole."""
    board = {"world_cpus": 1.1, "robot_cpus": 4.0, "memory_gb": 9.2, "boot_cpus": 4.0}
    asked = {"op": "holds", "kind": "a robot", "use": board, "boxes": []}
    held = machine.ask(asked)["holds"]
    assert held["count"] == 3 and "the worlds would use 4.40 CPUs at their busiest and share 2" in held["why"], held
    machine.keeper.look(Machine(CORES, 12.0, 122.0, 110.0, 800.0))
    first = machine.trial("first", kind="a robot", use=board, boxes=())
    assert "room" in said(first)
    second = machine.trial("second", kind="a robot", use=board, boxes=())
    why = said(second)["waits"]
    assert "never measured here may use 10.20 CPUs between them, and other programs leave 8.0 free" in why, why
    machine.keeper.look(Machine(CORES, 0.2, 122.0, 110.0, 800.0))
    assert "room" in said(second)
    first.close(), second.close()


def test_a_lone_trial_of_a_measured_kind_has_its_robots_boards_cores_and_never_one(machine):
    """A robot measured to use a tenth of a CPU, alone on the machine: the rest is as many cores as its own
    computer has (four), where its programs wake together and its world boots, not the one core a tenth of a CPU
    rounds up to; with no computer of its own (a world that steps its firmware itself), the two a boot takes.
    On a machine with one speed class the worlds have every other core that takes no GPU's interrupt."""
    uniform = tuple(placing.Core(c.cpus, interrupts=c.interrupts) for c in CORES)
    machine.keeper.look(Machine(uniform, 0.2, 122.0, 110.0, 800.0))
    machine.kinds.add("a robot", Use(world_cpus=0.45, robot_cpus=0.1, memory_gb=1.6, boot_cpus=1.5))
    line = wire.connect(machine.folder / wire.SOCKET)
    line.send({"op": "trial", "id": "lone", "kind": "a robot", "use": None, "boxes": [], "cores": 4.0})
    room_ = said(line)["room"]
    assert sorted(room_["rest"]) == [1, 2, 3, 4] and len(room_["worlds"]) == 14, room_
    line.close()
    deadline = time.monotonic() + 5
    while machine.states() and time.monotonic() < deadline:  # its owner gone, the keeper lets its room go
        time.sleep(0.02)
    hosted = machine.trial("hosted", kind="a robot", use=None, boxes=())
    assert len(said(hosted)["room"]["rest"]) == 2
    hosted.close()


def test_worlds_stay_on_fast_cores_while_their_peak_use_fits_with_headroom(machine):
    small = machine.trial("solo", use=CAMERA)
    sets = said(small)["room"]
    assert sets["worlds"] == list(FAST)
    assert set(sets["rest"]) == set(SLOW) - set(INTERRUPTS)
    # 6 CPUs need 10.5 with headroom. Both trials fit by sharing the remaining slow cores too.
    larger = machine.trial("other", kind="another", use={**CAMERA, "world_cpus": 5.59})
    assert "room" in said(larger)
    sets = machine.keeper.layout()
    assert set(FAST) < set(sets.worlds) and len(sets.worlds) >= 11
    assert sets.interrupts == INTERRUPTS and len(sets.rest) >= 3
    assert set(sets.worlds).isdisjoint(sets.rest)


def test_a_trial_is_counted_at_what_it_used_in_all_but_its_busiest_seconds(machine):
    """A world that used 0.45 of a CPU in 190 seconds and 2.3 in ten (a drawing context made again, its record
    written): its kind is counted at 0.45, since a burst of a second is what the worlds' headroom is for, and at the
    most memory it held. A trial whose every twentieth second is busy is counted at the busy ones."""
    for name, busy_every, world in (("steady", 20, 0.45), ("bursty", 10, 2.3)):
        line = machine.trial(name, kind=name, use={"world_cpus": 1.0, "robot_cpus": 1.0, "memory_gb": 4.0})
        assert "room" in said(line) and said(line, {"say": "boot"}) == {"boot": True}
        assert said(line, {"say": "up"}) == {"up": True}
        for second in range(200):
            burst = second % busy_every == 0
            machine.keeper.measured(name, world_cpus=2.3 if burst else 0.45, robot_cpus=0.1,
                                    memory_gb=3.0 if burst else 1.6, taken_gb=2.0)
        assert said(line, {"say": "ended", "what": "counted"}) == {"ended": True}
        assert "removed" in said(line, {"say": "remove"})
        kept = kinds_file.Kinds(machine.folder).use(name)
        assert (kept.world_cpus, kept.robot_cpus, kept.memory_gb) == (world, 0.1, 3.0), (name, kept)


def test_a_trial_this_machine_could_never_hold_is_refused_at_once_and_any_other_starts_alone(machine):
    """A solver promised thirty CPUs on a machine of twenty, or more memory than the machine has: waiting would
    change nothing, so it is told, by what does not fit, and holds no place in the order. But what a kind never run
    here is counted at is a ceiling, not a need: a match of two four-CPU robots with a four-CPU box a side, counted
    at seventeen CPUs with its world, starts when it is alone on the machine, where it can be measured; a second
    waits for the first."""
    for boxes, use, why in (([{"cpus": 30.0, "memory_gb": 2.0}], CAMERA, "guaranteed 30 CPUs"),
                            ([BOX], {**CAMERA, "memory_gb": 200.0}, "it needs 202.0 GB")):
        line = machine.trial("huge", kind="huge", use=use, boxes=boxes)
        answer = said(line)
        assert answer.get("never") is True and "this machine could never hold it" in answer["refused"], answer
        assert why in answer["refused"], answer
        assert machine.states() == {}
    match = {"world_cpus": 1.2, "robot_cpus": 8.0, "memory_gb": 9.6, "boot_cpus": 8.0}
    boxes = [{"cpus": 4.0, "memory_gb": 8.0}] * 2
    asked = {"op": "holds", "kind": "a match", "use": match, "boxes": boxes}
    assert machine.ask(asked)["holds"]["count"] == 1 and machine.ask(asked)["holds"]["never"] is None
    first = machine.trial("first", kind="a match", use=match, boxes=boxes)
    room = said(first)["room"]
    assert room["worlds"] and room["rest"], "its world has a core, whatever the rest was asked for"
    second = machine.trial("second", kind="a match", use=match, boxes=boxes)
    assert "waits" in said(second) and machine.states() == {"first": "Admitted", "second": "Waiting"}
    first.close()
    assert "room" in said(second)
    second.close()


def test_a_person_may_set_the_most_trials_at_once_and_what_the_trials_leave_free(keeper_here, monkeypatch):
    """The two limits a person may set, each read from its owner's environment and said with every trial it asks
    for (rtb/keeper/client.py's `limits`), on a machine of 20 CPUs and 128 GB that would take nine camera trials
    with a one-CPU box, 110 GB of it free. With the most at once set to 2, two have room and the third waits, by
    that reason. With three quarters of the machine left free, memory admits three (96 GB are kept of the 110 that
    are free, and each asks 3.8), and without boxes the CPUs admit five (their use of 0.48 CPU each may fill half
    of the 5 CPUs left to them). A value that is no limit is refused by what it should be, before anything is
    asked."""
    from rtb.hosts.room import NoRoom
    from rtb.keeper import client

    use = Use(**CAMERA)
    keeper_here.kinds.add("camera", use)  # a kind measured here: what it uses is held to the target's share
    boxed, bare = client.Ask("camera", use, (room.Share(**BOX),)), client.Ask("camera", use)
    assert client.limits() == room.Limits() and client.holds(boxed)["count"] == 9
    monkeypatch.setenv(client.MOST, "2")
    assert client.holds(boxed)["count"] == 2
    first, second = client.TrialLine("t0", boxed), client.TrialLine("t1", boxed)
    waits: list[str] = []
    with pytest.raises(NoRoom):
        client.TrialLine("t2", boxed, say=waits.append, wait_s=0.3)
    assert any("2 trials have room here, and the most at once is set to 2" in why for why in waits), waits
    monkeypatch.delenv(client.MOST)
    client.TrialLine("t3", boxed, wait_s=5).close()  # an owner that set none is held by none
    first.close(), second.close()
    for _ in range(500):  # a closed line's trial goes once the keeper has removed what it made
        if not keeper_here.trials:
            break
        time.sleep(0.01)
    assert keeper_here.trials == {}
    monkeypatch.setenv(client.LEAVE, "0.75")
    held = client.holds(boxed)
    assert held["count"] == 3 and "with 96.0 kept free" in held["why"], held
    held = client.holds(bare)
    assert held["count"] == 5 and "75% of the machine's left free as set" in held["why"], held
    for name, value in ((client.MOST, "0"), (client.MOST, "many"), (client.LEAVE, "1"), (client.LEAVE, "-0.1")):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match="RTB_MOST_TRIALS is a count of 1 or more and RTB_LEAVE_FREE a share"):
            client.holds(boxed)
        monkeypatch.delenv(name)
        monkeypatch.setenv(client.LEAVE, "0.75")


def test_a_void_the_machine_caused_lowers_what_trials_may_fill_and_clean_trials_raise_it_again(machine):
    """The gate corrects the room: the share of the free CPUs that trials may fill starts at a half, falls by a fifth
    at a void the machine caused and is held there, is moved by no void of another cause, and rises by five points
    once twenty trials in a row have counted and the hold is over. A trial that never ran teaches nothing."""
    def share() -> float:
        return machine.ask({"op": "status"})["target"]["share"]

    assert machine.ask({"op": "status"})["target"] == {"state": "Profiling", "share": target.START}
    lived(machine.trial("clean"))
    assert machine.ask({"op": "status"})["target"] == {"state": "Steady", "share": 0.5}
    lived(machine.trial("stalled"), "machine")
    assert machine.ask({"op": "status"})["target"] == {"state": "BackedOff", "share": 0.4}
    lived(machine.trial("unseen"), "other")
    never_ran = machine.trial("never ran")
    assert "room" in said(never_ran) and said(never_ran, {"say": "ended", "what": "machine"}) == {"ended": True}
    never_ran.close()
    assert share() == 0.4
    machine.keeper.clock = lambda: time.monotonic() + target.HOLD_S + 1  # the hold is over
    for n in range(target.CLEAN_RUN):
        assert share() == 0.4
        lived(machine.trial(f"clean {n}"))
    assert machine.ask({"op": "status"})["target"] == {"state": "Steady", "share": 0.45}


def test_boots_start_while_their_bursts_fit_the_rest_of_the_machine_and_one_always_may(machine):
    """A trial boots on the rest of the machine, where its box and its robot will run, off the worlds' cores. A kind
    whose boot takes six CPUs, where two trials have three there between them: one boots, and a second waits for the
    first to be up, though both have room. Two whose boots take one CPU each boot together."""
    heavy = {**CAMERA, "boot_cpus": 6.0}
    first, second = machine.trial("a", use=heavy), machine.trial("b", use=heavy)
    assert "room" in said(first) and "room" in said(second)
    assert said(first, {"say": "boot"}) == {"boot": True} and machine.keeper.booting("a")
    second.send({"say": "boot"})
    with pytest.raises(TimeoutError):
        second.receive(0.5)
    assert said(first, {"say": "up"}) == {"up": True} and not machine.keeper.booting("a")
    assert second.receive(5.0) == {"boot": True} and said(second, {"say": "up"}) == {"up": True}
    light = {**CAMERA, "boot_cpus": 1.0}
    third, fourth = machine.trial("c", use=light), machine.trial("d", use=light)
    assert "room" in said(third) and "room" in said(fourth)
    assert said(third, {"say": "boot"}) == said(fourth, {"say": "boot"}) == {"boot": True}


def test_memory_holds_a_trial_back_by_what_the_trials_that_run_have_yet_to_take(tmp_path):
    """43 GB free, 6.1 kept free: nine camera trials whose boxes are guaranteed 2 GB each have room (3.8 GB each), and
    the tenth waits for memory though the machine still shows it free, since the nine have taken none of theirs."""
    made = Machined(tmp_path, free_gb=43.0)
    try:
        lines = []  # each held open: a line that closes is its trial's end
        for n in range(9):
            lines.append(made.trial(f"t{n}", boxes=({"cpus": 0.5, "memory_gb": 2.0},)))
            assert "room" in said(lines[-1])
        lines.append(made.trial("t9", boxes=({"cpus": 0.5, "memory_gb": 2.0},)))
        why = said(lines[-1])["waits"]
        assert "it needs 3.8 GB" in why and "34.2 of it promised to the trials that run" in why, why
    finally:
        made.server.close()


def test_a_trial_taken_up_again_with_another_keeper_has_the_room_it_had(machine):
    """A keeper that dies stops no trial. Its owner's next word goes to the keeper that follows, which did not admit
    the trial: it is held there as running, and is ended and removed as any other."""
    line = wire.connect(machine.folder / wire.SOCKET)
    line.send({"op": "trial", "id": "ran on", "kind": "camera", "use": CAMERA, "boxes": [BOX], "resume": True})
    assert "room" in said(line) and machine.states() == {"ran on": "Up"}
    assert said(line, {"say": "ended", "what": "counted"}) == {"ended": True}
    assert said(line, {"say": "remove"})["removed"] == ["rtb-world-ran on"]
    assert machine.states() == {}


def test_trials_found_with_no_line_are_the_keepers_to_remove_once_their_owners_have_had_their_time(machine):
    """What a keeper before this one left running: each trial has a while for its owner to come back. One whose
    owner does is its owner's again; the other's is an orphan, and the keeper removes it."""
    machine.server.adopt({"kept", "left"}, now=100.0)
    line = wire.connect(machine.folder / wire.SOCKET)
    line.send({"op": "trial", "id": "kept", "kind": "camera", "use": CAMERA, "boxes": [BOX], "resume": True})
    assert "room" in said(line)
    assert machine.server.orphans(now=101.0) == set()
    assert machine.server.orphans(now=100.0 + 10_000) == {"left"} and machine.server.orphans(now=100.0 + 10_000) == set()


def until(done, wait_s: float = 5.0) -> None:
    """Wait for `done()`, `wait_s` at the most."""
    deadline = time.monotonic() + wait_s
    while not done():
        assert time.monotonic() < deadline, "not in time"
        time.sleep(0.01)


def owned(folder: Path, monkeypatch):
    """rtb/keeper/client.py, its keeper the one whose door is in `folder`, and a trial's line looked at often."""
    from rtb.keeper import client

    monkeypatch.setattr(client, "ensure", lambda: folder / wire.SOCKET)
    monkeypatch.setattr(client, "ident", lambda: "rtb-keeper-test")
    monkeypatch.setattr(client, "HOLD_S", 0.05)
    return client


def line_for(client, ident: str):
    """A trial's line as its owner holds it, for a camera trial with one box."""
    return client.TrialLine(ident, client.Ask("camera", Use(**CAMERA), (room.Share(**BOX),), ("gpu:0",)))


def test_a_keeper_slower_to_answer_than_its_owner_waits_keeps_the_trial_and_answers_it_again(machine, monkeypatch):
    """`up` answered later than its owner waits (the keeper's placing held up): the owner takes its line up again
    and says it again, which is answered as done; the line it left removes nothing as it closes, and the trial is up,
    its folder kept. Until 2 December 2026 the keeper removed the trial as that line closed, and the owner's second
    `up` was refused: a void."""
    client = owned(machine.folder, monkeypatch)
    monkeypatch.setattr(client, "ANSWER_S", 0.2)
    held_up, placed = threading.Event(), []

    def place():
        placed.append(1)
        if len(placed) == 1:  # the first `up`'s, held up past its owner's wait
            held_up.wait(5)

    machine.server.place = place
    line = line_for(client, "t")
    line.boot()
    line.up()  # answered on the line taken up again
    held_up.set()
    until(lambda: machine.server.lines == 1)  # the line it left, its answer sent to nobody, has ended
    assert machine.states() == {"t": "Up"} and machine.removed == [] and (machine.folder / "trials" / "t").is_dir()
    line.ended(target.What.COUNTED)
    assert line.remove()[0] == ["rtb-world-t"] and machine.removed == ["t"]
    line.close()


def test_a_keeper_that_answers_before_its_owners_next_line_comes_removes_nothing(machine, monkeypatch):
    """`up` answered after its owner gave up waiting and before the line it takes up again reaches the keeper: the
    line given up on is still open, so the answer finds it, and it is closed once the next line is the trial's, its
    close removing nothing. Until 2 December 2026 it was closed first: the answer met a closed line that was still the
    trial's, and the keeper removed the live trial, its folder with it, before the next line came."""
    from rtb.keeper import serve

    client = owned(machine.folder, monkeypatch)
    monkeypatch.setattr(client, "ANSWER_S", 0.2)
    held_up, answered, again = threading.Event(), threading.Event(), threading.Event()
    machine.server.place = lambda: held_up.wait(5)  # the first `up`'s placing, past its owner's wait

    class Watched(wire.Line):
        def send(self, message: dict) -> None:
            try:
                super().send(message)
            finally:
                if message == {"up": True}:
                    answered.set()

        def receive(self, timeout_s: float | None = None) -> dict:
            if answered.is_set():
                again.set()  # its keeper has answered, and reads its line again
            return super().receive(timeout_s)

    monkeypatch.setattr(serve, "Line", Watched)
    took = []

    def ensure() -> Path:
        took.append(1)
        if len(took) == 2:  # the line taken up again: the keeper answers the one given up on before it comes
            held_up.set()
            until(lambda: again.is_set() or machine.removed)
        return machine.folder / wire.SOCKET

    monkeypatch.setattr(client, "ensure", ensure)
    line = line_for(client, "t")
    line.boot()
    line.up()  # answered on the line taken up again
    until(lambda: machine.server.lines == 1)  # the line given up on, closed
    assert machine.states() == {"t": "Up"} and machine.removed == [] and (machine.folder / "trials" / "t").is_dir()
    line.ended(target.What.COUNTED)
    assert line.remove()[0] == ["rtb-world-t"] and machine.removed == ["t"]
    line.close()


def test_a_trials_line_is_taken_up_again_whatever_fails_as_it_is(tmp_path, monkeypatch):
    """The thread that takes a trial's line up again outlives any failure of a try: here the first, a Docker slow to
    say whose a keeper's name is (`subprocess.TimeoutExpired`). Until 2 December 2026 that ended the thread, the line
    was never taken up again, and the next keeper removed the trial as an orphan."""
    from rtb.keeper import serve

    served: list[wire.Line] = []
    monkeypatch.setattr(serve, "Line", lambda conn: served.append(wire.Line(conn)) or served[-1])
    first = Machined(tmp_path)
    client = owned(tmp_path, monkeypatch)
    failures = [subprocess.TimeoutExpired(["docker", "inspect"], 20.0)]
    died = threading.Event()

    def ensure() -> Path:
        if died.is_set() and failures:
            raise failures.pop()
        return tmp_path / wire.SOCKET

    monkeypatch.setattr(client, "ensure", ensure)
    up = line_for(client, "up")
    up.boot()
    up.up()
    died.set()
    first.server.close()  # its keeper dies, and every line it held with it
    for line in served:
        line.sock.shutdown(socket.SHUT_RDWR)
    until(lambda: first.server.lines == 0 and not failures)
    second = Machined(tmp_path)
    try:
        second.server.adopt({"up"})
        until(lambda: not second.server.waited_for())
        assert second.states() == {"up": "Up"} and second.removed == []
        up.ended(target.What.COUNTED)
        assert up.remove()[0] == ["rtb-world-up"]
        up.close()
    finally:
        second.server.close()


def test_a_trial_taken_up_again_with_a_keeper_slow_to_start_waits_for_room_from_its_first_answer(tmp_path,
                                                                                              monkeypatch):
    """A line taken up again waits START_S for its room from the keeper's first answer, not from before the keeper was
    started (`ensure`), which may take most of START_S. Until 2 December 2026 it had what was left, here nothing: its
    owner gave up as the next keeper made its first look at the machine, and the keeper removed the trial."""
    from rtb.keeper import serve

    served: list[wire.Line] = []
    monkeypatch.setattr(serve, "Line", lambda conn: served.append(wire.Line(conn)) or served[-1])
    first = Machined(tmp_path)
    client = owned(tmp_path, monkeypatch)
    monkeypatch.setattr(client, "START_S", 2.0)
    died = threading.Event()

    def ensure() -> Path:
        if died.is_set():
            time.sleep(2.1)  # the next keeper's start, past START_S
        return tmp_path / wire.SOCKET

    monkeypatch.setattr(client, "ensure", ensure)
    up = line_for(client, "up")
    up.boot()
    up.up()
    died.set()
    first.server.close()  # its keeper dies, and every line it held with it
    for line in served:
        line.sock.shutdown(socket.SHUT_RDWR)
    until(lambda: first.server.lines == 0)
    second = Machined(tmp_path, looked=False)
    try:
        second.server.adopt({"up"})
        until(lambda: not second.server.waited_for())  # its owner is at the door, its keeper started
        time.sleep(1.2)  # its owner waits for room a second at a time: one such wait ends before the first look
        second.look()
        until(lambda: up.room and second.server.lines == 1)
        assert second.removed == [] and second.states() == {"up": "Up"}
        up.ended(target.What.COUNTED)
        assert up.remove()[0] == ["rtb-world-up"] and second.removed == ["up"]
        up.close()
    finally:
        second.server.close()


def test_a_connection_the_keepers_door_takes_counts_before_its_thread_starts(machine):
    """So an idle end (`close_if_idle`) never comes between the door's taking a connection and its thread's start:
    until 2 December 2026 the thread counted it, and an end that came between ended the keeper under its asker."""
    started, go = threading.Event(), threading.Event()
    serve_line = machine.server._serve

    def late(line: wire.Line) -> None:
        started.set()
        go.wait(5)
        serve_line(line)

    machine.server._serve = late
    line = wire.connect(machine.folder / wire.SOCKET)
    try:
        assert started.wait(5)
        assert not machine.server.close_if_idle(0.0) and machine.server.lines == 1
    finally:
        go.set()
    assert "target" in said(line, {"op": "status"})


def test_a_move_that_fails_in_the_keeper_is_refused_and_the_trial_stays(machine):
    """Its log unwritten (a full disk) or its world not placed: the keeper answers what it can and keeps the trial,
    whose line alone says whether its owner is there; and a move said again is answered as done, and made once.
    Until 2 December 2026 either failure closed the line, and the keeper removed a live trial as an owner's that had
    gone."""
    def say(text: str) -> None:
        if "is up" in text:
            raise OSError(28, "No space left on device")

    machine.server.say = say
    line = machine.trial("t")
    assert "room" in said(line) and said(line, {"say": "boot"}) == {"boot": True}
    assert said(line, {"say": "up"}) == {"up": True}, "a log that cannot be written decides nothing"

    def place() -> None:
        raise OSError("Docker did not answer")

    machine.server.place = place
    assert said(line, {"say": "up"}) == {"refused": "OSError: Docker did not answer"}
    assert said(line, {"say": "ended", "what": "counted"}) == {"ended": True} and machine.removed == []
    moved = machine.keeper.target
    assert said(line, {"say": "ended", "what": "counted"}) == {"ended": True} and machine.keeper.target == moved
    assert "removed" in said(line, {"say": "remove"}) and machine.removed == ["t"]


def test_a_keeper_that_dies_stops_no_trial_its_owners_take_their_lines_up_again_at_once(tmp_path, monkeypatch):
    """Its trials' owners take their lines up again with the next keeper as soon as theirs close, each as it was, up
    or booting, so the next keeper holds them from its first moments and a booting one comes up there. Until 2
    December 2026 an owner did so only at its next word, minutes later for one that was up, by when the next keeper
    had removed it; and one that was booting was refused its `up`."""
    from rtb.keeper import serve

    served: list[wire.Line] = []
    monkeypatch.setattr(serve, "Line", lambda conn: served.append(wire.Line(conn)) or served[-1])
    first = Machined(tmp_path)
    client = owned(tmp_path, monkeypatch)
    up, booting = line_for(client, "up"), line_for(client, "booting")
    up.boot()
    up.up()
    booting.boot()
    first.server.close()  # its keeper dies, and every line it held with it
    for line in served:
        line.sock.shutdown(socket.SHUT_RDWR)
    until(lambda: first.server.lines == 0)
    second = Machined(tmp_path)
    try:
        second.server.adopt({"up", "booting"})
        until(lambda: not second.server.waited_for())
        assert second.states() == {"up": "Up", "booting": "Booting"}
        booting.up()
        for line in (up, booting):
            line.ended(target.What.COUNTED)
            line.remove()
            line.close()
        assert sorted(second.removed) == ["booting", "up"]
    finally:
        second.server.close()


def test_a_keeper_just_started_tells_the_trials_taken_up_again_where_they_run_after_its_first_look_and_removes_none(
        tmp_path, monkeypatch):
    """The keeper that follows one that died opens its door before its first look at the machine
    (rtb/keeper/__main__.py), and the owners of the trials it finds are at its door at once. Each trial taken up again
    waits for that look, then has its room; none is removed. Until 2 December 2026 the keeper answered them before
    the look, failed on a layout it did not have, and removed each trial as an owner's that had gone: three of four
    long trials in a run were lost to a keeper's death (the review's K1)."""
    from rtb.keeper import serve

    served: list[wire.Line] = []
    monkeypatch.setattr(serve, "Line", lambda conn: served.append(wire.Line(conn)) or served[-1])
    first = Machined(tmp_path)
    client = owned(tmp_path, monkeypatch)
    up = line_for(client, "up")
    up.boot()
    up.up()
    first.server.close()  # its keeper dies, and every line it held with it
    for line in served:
        line.sock.shutdown(socket.SHUT_RDWR)
    until(lambda: first.server.lines == 0)
    second = Machined(tmp_path, looked=False)
    try:
        second.server.adopt({"up"})
        until(lambda: not second.server.waited_for())  # its owner is at the door
        time.sleep(0.3)  # its owner looks at its line six times meanwhile
        assert second.removed == [] and second.states() == {"up": "Up"}
        second.look()
        up.ended(target.What.COUNTED)  # said on the line its owner took up again
        assert up.remove()[0] == ["rtb-world-up"] and second.removed == ["up"]
        up.close()
    finally:
        second.server.close()


def test_a_failure_of_the_keepers_own_ends_a_line_and_removes_no_trial_its_owner_takes_it_up_again(machine):
    """What the keeper could not do as a trial's line was taken up again (here, read its kinds' file) ends that line,
    refused, and nothing more: only its owner's end of a line is its owner's going (rtb/keeper/wire.py). The trial
    waits for its owner as one found with no line does, and its owner's next line has it as it was. Until 2 December
    2026 any such failure removed the live trial."""
    def line(**said) -> wire.Line:
        taken = wire.connect(machine.folder / wire.SOCKET)
        taken.send({"op": "trial", "id": "t", "kind": "camera", "use": CAMERA, "boxes": [BOX], **said})
        return taken

    first = line()
    assert "room" in said(first) and said(first, {"say": "boot"}) == {"boot": True}
    use_of = machine.server.use_of

    def unreadable(kind: str, use: dict | None) -> Use:
        raise OSError(5, "Input/output error")

    machine.server.use_of = unreadable
    again = line(resume=True, booting=True)
    assert said(again) == {"refused": "OSError: [Errno 5] Input/output error"}
    again.close()
    first.close()  # the line its owner left for the one refused: no longer the trial's
    until(lambda: machine.server.lines == 0)
    assert machine.removed == [] and machine.states() == {"t": "Booting"} and machine.server.waited_for() == {"t"}
    machine.server.use_of = use_of
    last = line(resume=True, booting=True)
    assert "room" in said(last) and machine.server.waited_for() == set()
    assert said(last, {"say": "up"}) == {"up": True} and machine.states() == {"t": "Up"}
    assert "removed" in said(last, {"say": "remove"}) and machine.removed == ["t"]


def test_a_trial_the_keeper_does_not_hold_is_placed_by_nobody_until_its_owner_is_back(tmp_path):
    """One a keeper before this one held, found by its label: its containers stay where they run, never moved onto
    a rest of one CPU by a layout that counts no trial, until its owner takes its line up again; then it is placed
    as any trial is."""
    from rtb.keeper import measuring

    made = Machined(tmp_path)
    try:
        docker, probe = Docker(), Readings()
        labelled(docker, "rtb-keeper-a", "t")
        probe.used = {name: [0, 2**30] for name in docker.things["container"]}
        measure = measuring.Measuring(made.keeper, docker, tmp_path, "rtb-keeper-a", CORES, probe=probe)
        made.server.adopt({"t"})
        measure.look()
        assert docker.placed == []
        line = wire.connect(tmp_path / wire.SOCKET)
        line.send({"op": "trial", "id": "t", "kind": "camera", "use": CAMERA, "boxes": [BOX], "resume": True})
        assert "room" in said(line)
        measure.look()
        rest, worlds = placing.text(made.keeper.layout().rest), placing.text(made.keeper.layout().worlds)
        assert sorted(docker.placed) == [("rtb-box-t", rest), ("rtb-robot-t", rest), ("rtb-world-t", worlds)]
        line.close()
    finally:
        made.server.close()


def test_two_keepers_adding_to_one_machines_kinds_at_once_each_write_a_file_of_their_own(tmp_path):
    """Every keeper's container gives it the process ID 1: a file named by it was one file for two keepers, and two
    trials that ended at once lost a row, left the kinds unreadable or failed the trial's `ended`."""
    failed: list[str] = []

    def adds(kinds: kinds_file.Kinds, kind: str) -> None:
        try:
            for _ in range(100):
                if (why := kinds.add(kind, Use(0.5, 0.1, 1.0))) is not None:
                    failed.append(why)
        except Exception as e:  # noqa: BLE001 (the test's finding)
            failed.append(f"{type(e).__name__}: {e}")

    threads = [threading.Thread(target=adds, args=(kinds_file.Kinds(tmp_path), kind)) for kind in "ab"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failed == []
    assert set(json.loads((tmp_path / kinds_file.FILE).read_text(encoding="utf-8"))) == {"a", "b"}
    assert {path.name for path in tmp_path.iterdir()} == {kinds_file.FILE, "measured.lock"}


def test_competing_keepers_keep_both_samples_and_replay_a_completion_once(tmp_path, monkeypatch):
    """Pause the first atomic replace until the peer attempts the lock (formerly its own replace)."""
    from concurrent.futures import ThreadPoolExecutor
    from rtb.hosts import machine

    first, peer, retry = (kinds_file.Kinds(tmp_path) for _ in range(3))
    staged, competing = threading.Event(), threading.Event()
    replace, lock = kinds_file.os.replace, machine.file_lock

    def publish(src, dst):
        if staged.is_set():
            competing.set()
        else:
            staged.set()
            assert competing.wait(5)
        replace(src, dst)

    def locking(path):
        if staged.is_set():
            competing.set()
        return lock(path)

    monkeypatch.setattr(kinds_file.os, "replace", publish)
    monkeypatch.setattr(machine, "file_lock", locking)
    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(first.add, "camera", Use(**CAMERA), device="gpu:0", draw_s=.1, trial="a")
        assert staged.wait(5)
        assert peer.add("camera", Use(**CAMERA), device="gpu:0", draw_s=.3, trial="b") is None
        assert pending.result() is None
    ask = room.Ask("camera", Use(**CAMERA), device="gpu:0")
    disk = kinds_file.Kinds(tmp_path)
    assert disk.use("camera").trials == 2 and disk.priced(ask).use.draw_s == pytest.approx(.2)
    assert retry.add("camera", Use(**CAMERA), device="gpu:0", draw_s=.1, trial="a") is None
    assert retry.use("camera").trials == 2 and retry.priced(ask).use.draw_s == pytest.approx(.2)
    assert retry.seen == kinds_file.Kinds(tmp_path).seen == disk.seen
    assert {p.name for p in tmp_path.iterdir()} == {kinds_file.FILE, "measured.lock"}


@pytest.mark.parametrize("failure", ["lock", "read", "publish"])
def test_kinds_write_failures_keep_local_measurements_without_partial_files(tmp_path, monkeypatch, failure):
    from rtb.hosts import machine

    kinds = kinds_file.Kinds(tmp_path)
    assert kinds.add("camera", Use(**CAMERA), trial="first") is None

    def fail(*args):
        raise OSError("full")

    if failure == "read":
        with monkeypatch.context() as startup:
            startup.setattr(kinds_file.Kinds, "_read", fail)
            assert kinds_file.Kinds(tmp_path).use("camera") is None
    targets = {"lock": (machine, "file_lock"), "read": (kinds, "_read"), "publish": (kinds_file.os, "replace")}
    monkeypatch.setattr(*targets[failure], fail)
    assert "full" in kinds.add("camera", Use(**CAMERA), trial="next")
    assert kinds.use("camera").trials == 2 and kinds_file.Kinds(tmp_path).use("camera").trials == 1
    assert {p.name for p in tmp_path.iterdir()} == {kinds_file.FILE, "measured.lock"}


def test_a_closed_keepers_door_leaves_no_thread_waiting_in_it(machine):
    """On Linux a socket closed under a thread that waits in its `accept` does not wake it: until 2 December 2026
    each keeper's close (a test's stand-in keeper's, every test) left its door's thread and socket behind."""
    machine.server.close()
    assert not machine.server.thread.is_alive()


def test_a_keeper_ends_only_with_no_line_open_and_no_trial_held_and_takes_no_line_as_it_ends(machine):
    """Its idle end is one move with the look that finds it idle: a connection that comes as it ends is refused,
    and its asker starts the next keeper."""
    line = machine.trial("t")
    assert "room" in said(line)
    assert not machine.server.close_if_idle(0.0)
    assert said(line, {"say": "boot"}) == {"boot": True} and "removed" in said(line, {"say": "remove"})
    line.close()
    until(lambda: machine.server.lines == 0)
    assert machine.server.close_if_idle(0.0)
    with pytest.raises(OSError):
        wire.connect(machine.folder / wire.SOCKET)


def test_the_worlds_have_the_fastest_cores_the_rest_what_they_need_and_nothing_a_gpus_interrupt_cpu():
    sets = placing.layout(CORES, 8.56)  # eight boxes guaranteed a CPU each, and their robots' use
    assert sets.rest == (1, 2, 3, 4, 5, 10, 11, 13, 14) and sets.worlds == (6, 7, 8, 9, 15, 16, 17, 18, 19)
    assert sets.interrupts == INTERRUPTS and not set(INTERRUPTS) & set(sets.watched)
    idle = placing.layout(CORES, 0.0)
    assert len(idle.rest) == 1 and len(idle.worlds) == 17, "with nothing asked the rest has one core"
    assert placing.text(sets.worlds) == "6-9,15-19" and placing.text((3,)) == "3"
    threaded = (placing.Core((0, 4), 0, True), placing.Core((1, 5), 0), placing.Core((2, 6), 0), placing.Core((3, 7), 0))
    whole = placing.layout(threaded, 1.5)
    assert whole.rest == (1, 5) and whole.worlds == (2, 3, 6, 7), "a core's two threads are placed together"


# ------------------------------------------------------------------------------------ measuring, placing, cleaning
class Docker:
    """Docker's engine, stood in for: containers, volumes and networks with their labels, and what was asked of it."""

    def __init__(self):
        self.things = {"container": {}, "volume": {}, "network": {}}  # by kind: name -> labels
        self.placed: list[tuple[str, str]] = []
        self.refuse: set[str] = set()  # names it refuses to remove, once each

    def add(self, kind: str, name: str, **labels: str) -> None:
        self.things[kind][name] = {key.replace("_", "."): value for key, value in labels.items()}

    def _with(self, kind: str, labels: dict) -> list[dict]:
        return [{"Id": name, "Name": name, "Names": [f"/{name}"], "State": "running", "Labels": dict(has)}
                for name, has in self.things[kind].items()
                if all(key in has and (value is None or has[key] == value) for key, value in labels.items())]

    def containers(self, labels): return self._with("container", labels)
    def volumes(self, labels): return self._with("volume", labels)
    def networks(self, labels): return self._with("network", labels)

    def place(self, container, cpus=None, weight=None):
        self.placed.append((container, cpus))

    def _remove(self, kind: str, name: str) -> bool:
        from rtb.keeper.engine import EngineError

        if name in self.refuse:
            self.refuse.discard(name)
            raise EngineError(409, f"{name} is in use", f"DELETE {name}")
        return self.things[kind].pop(name, None) is not None

    def remove_container(self, name): return self._remove("container", name)
    def remove_volume(self, name): return self._remove("volume", name)
    def remove_network(self, name): return self._remove("network", name)


class Counting(Docker):
    """The engine, counting each container's own writes: `wrote`, by name, and those it cannot count in the time
    it is given (`uncountable`). Each count asked is kept, in order (`counted`)."""

    def __init__(self):
        super().__init__()
        self.sizes: dict[str, int] = {}
        self.uncountable: set[str] = set()
        self.counted: list[str] = []

    def wrote(self, container: str, timeout_s: float) -> int | None:
        self.counted.append(container)
        if container in self.uncountable:
            raise TimeoutError(f"no count of {container} in {timeout_s:g} s")
        return self.sizes.get(container)


def test_a_look_at_a_trials_disk_counts_its_own_containers_and_tells_a_file_bomb_from_a_slow_engine(monkeypatch):
    """A trial's owner asks what its robot's container and its solver's box wrote. The keeper counts each alone, of
    the trial's own containers and no other's (another trial's of the same name's end, a container that has gone),
    and says what is free on Docker's disk. One whose files the engine cannot count in time (an inode bomb: millions
    of empty files, under any cap in bytes) is told as uncounted, for its owner to hold to its cap, where the
    trial's world, which no solver writes to, can be counted; where the world's cannot either, the engine or the
    disk is why, and the look fails."""
    from rtb.keeper import disk
    from rtb.keeper.engine import EngineError

    monkeypatch.setattr(disk, "free_bytes", lambda: 77 * 2**30)
    docker = Counting()
    labelled(docker, "rtb-keeper-a", "mine")
    labelled(docker, "rtb-keeper-a", "other", named="theirs")
    docker.sizes = {"rtb-robot-mine": 5, "rtb-box-mine": 7 * 2**30, "rtb-box-theirs": 9}
    seen = disk.look(docker, "rtb-keeper-a", "mine", ["rtb-robot-mine", "rtb-box-mine", "rtb-box-theirs", "rtb-gone"])
    assert seen["sizes"] == {"rtb-robot-mine": 5, "rtb-box-mine": 7 * 2**30} and seen["uncounted"] == []
    assert seen["free"] == 77 * 2**30 and seen["took"] >= 0.0 and docker.counted == ["rtb-robot-mine", "rtb-box-mine"]

    docker.uncountable, docker.counted = {"rtb-box-mine"}, []
    seen = disk.look(docker, "rtb-keeper-a", "mine", ["rtb-robot-mine", "rtb-box-mine"])
    assert seen["uncounted"] == ["rtb-box-mine"] and seen["sizes"] == {"rtb-robot-mine": 5}
    assert docker.counted == ["rtb-robot-mine", "rtb-box-mine", "rtb-world-mine"], "the world's, to tell whose fault"

    docker.uncountable = {"rtb-box-mine", "rtb-world-mine"}
    with pytest.raises(EngineError, match="the world's among them"):
        disk.look(docker, "rtb-keeper-a", "mine", ["rtb-robot-mine", "rtb-box-mine"])

    # Fast cgroup v2 pre-filter: skips SizeRw when well under cap, falls back to exact SizeRw near cap / slab / exact=True
    docker.uncountable, docker.counted = set(), []
    caps = {"rtb-robot-mine": 4 * 2**30, "rtb-box-mine": 10 * 2**30}
    bounds = {"rtb-robot-mine": (1024, 1024), "rtb-box-mine": (50 * 2**20, 4 * 2**20)}
    monkeypatch.setattr(disk, "cgroup_write_bound", lambda cid: bounds.get(cid))
    seen = disk.look(docker, "rtb-keeper-a", "mine", ["rtb-robot-mine", "rtb-box-mine"], caps=caps)
    assert docker.counted == [] and seen["fast_skipped"] == 2
    assert seen["sizes"] == {"rtb-robot-mine": 1024, "rtb-box-mine": 50 * 2**20}

    # Approaching cap (>= 50%) triggers exact SizeRw
    bounds["rtb-box-mine"] = (6 * 2**30, 4 * 2**20)
    seen = disk.look(docker, "rtb-keeper-a", "mine", ["rtb-robot-mine", "rtb-box-mine"], caps=caps)
    assert docker.counted == ["rtb-box-mine"] and seen["sizes"]["rtb-box-mine"] == 7 * 2**30

    # Slab spike (many empty files) or exact=True triggers exact SizeRw
    docker.counted = []
    bounds["rtb-box-mine"] = (4096, 200 * 2**20)
    seen = disk.look(docker, "rtb-keeper-a", "mine", ["rtb-robot-mine", "rtb-box-mine"], caps=caps)
    assert docker.counted == ["rtb-box-mine"]

    docker.counted = []
    bounds["rtb-box-mine"] = (4096, 4096)
    seen = disk.look(docker, "rtb-keeper-a", "mine", ["rtb-robot-mine", "rtb-box-mine"], caps=caps, exact=True)
    assert docker.counted == ["rtb-robot-mine", "rtb-box-mine"] and seen["fast_skipped"] == 0


def labelled(docker: Docker, keeper: str, trial: str, named: str | None = None) -> None:
    """A trial's things as its owner makes them: a world, a robot and a box, a volume and a network, their names
    ending in `named` (the trial's, by default)."""
    end = named or trial
    for part, name in (("world", f"rtb-world-{end}"), ("robot", f"rtb-robot-{end}"), ("box", f"rtb-box-{end}")):
        docker.add("container", name, robotaskbench_keeper=keeper, robotaskbench_trial=trial, robotaskbench_part=part)
    docker.add("volume", f"rtb-rt-{end}", robotaskbench_keeper=keeper, robotaskbench_trial=trial)
    docker.add("network", f"rtb-net-{end}", robotaskbench_keeper=keeper, robotaskbench_trial=trial)


def test_a_keeper_removes_a_trials_things_by_its_own_label_and_nothing_else(monkeypatch):
    """Two keepers' trials, another project's container and one of an older RTB's, with names like a trial's: removing
    a trial takes its containers, its volume and its network, and leaves every other thing. A removal Docker refuses
    is tried again; the sweep takes what trials the keeper does not hold left, and still nothing of another's."""
    from rtb.keeper import cleaning

    monkeypatch.setattr(cleaning, "AGAIN_S", 0.01)
    docker = Docker()
    for trial in ("mine", "kept", "stray"):
        labelled(docker, "rtb-keeper-a", trial)
    labelled(docker, "rtb-keeper-b", "mine", named="theirs")  # another tree's keeper's trial of the same id
    docker.add("container", "rtb-world-0f0f0f0f", robotaskbench="rtb-world-0f0f0f0f")  # an older RTB's, by its name
    docker.add("container", "someone-elses-database")
    docker.refuse = {"rtb-net-mine"}
    cleaner = cleaning.Cleaning(docker, "rtb-keeper-a", cpus=20)
    removed, left = cleaner.remove("mine")
    assert sorted(removed) == ["rtb-box-mine", "rtb-net-mine", "rtb-robot-mine", "rtb-rt-mine", "rtb-world-mine"]
    assert left == []
    others = {"rtb-world-0f0f0f0f", "someone-elses-database"}
    assert others <= set(docker.things["container"]) and len(docker.things["container"]) == 3 * 3 + 2
    assert {has["robotaskbench.keeper"] for has in docker.things["network"].values()} == {"rtb-keeper-a", "rtb-keeper-b"}
    removed, left = cleaner.sweep(lambda: {"kept"})
    assert sorted(removed) == ["rtb-box-stray", "rtb-net-stray", "rtb-robot-stray", "rtb-rt-stray", "rtb-world-stray"]
    assert sorted(docker.things["volume"]) == ["rtb-rt-kept", "rtb-rt-theirs"] and others <= set(docker.things["container"])


@pytest.mark.stack(lane="stack", robots=())  # Docker itself, and no robot's stack
def test_with_docker_itself_a_keeper_sees_removes_and_places_only_what_carries_its_own_label():
    """The same as above with no stand-in: two keepers' trials and a thing that carries no keeper's label, each a
    container (made, never started), a volume and a network, named alike. The engine lists a keeper only its own;
    removing its trial takes that trial's three things and no other; its sweep takes the trial it does not hold and
    still nothing of another's; and a container is put on the CPUs asked. So a keeper on a machine other work
    shares touches nothing it did not start."""
    import uuid

    from rtb.hosts import docker_cli
    from rtb.install import images
    from rtb.keeper import cleaning
    from rtb.keeper.engine import Engine

    if not docker_cli.docker_ready():
        pytest.skip("Docker isn't running")
    run = uuid.uuid4().hex[:8]
    mine, theirs = f"rtb-keeper-test-{run}-a", f"rtb-keeper-test-{run}-b"
    images.ensure("world")
    image = images.ref("world")
    made: dict[str, list[str]] = {"container": [], "volume": [], "network": []}

    def things(end: str, keeper: str | None, trial: str | None) -> None:
        said = [arg for name, value in ((wire.KEEPER, keeper), (wire.TRIAL, trial)) if value
                for arg in ("--label", f"{name}={value}")]
        for kind, name, command in (("container", f"rtb-world-{run}-{end}", ("create", "--name")),
                                    ("volume", f"rtb-rt-{run}-{end}", ("volume", "create")),
                                    ("network", f"rtb-net-{run}-{end}", ("network", "create", "--internal"))):
            tail = [name, *said, image, "true"] if kind == "container" else [*said, name]
            docker_cli.docker(*command, *tail)
            made[kind].append(name)

    def there() -> set[str]:
        found = set()
        for kind, listing in (("container", ("ps", "-a")), ("volume", ("volume", "ls")), ("network", ("network", "ls"))):
            names = docker_cli.docker(*listing, "--format", "{{.Names}}" if kind == "container" else "{{.Name}}")
            found |= set(names.split()) & set(made[kind])
        return {name.rsplit("-", 1)[-1] + ":" + name.split("-")[1] for name in found}

    every = lambda *ends: {f"{end}:{kind}" for end in ends for kind in ("world", "rt", "net")}  # noqa: E731
    try:
        things("one", mine, "one"), things("stray", mine, "stray"), things("kept", mine, "kept")
        things("other", theirs, "one")  # another keeper's trial of the same id
        things("none", None, None)  # and what no keeper started
        engine = Engine()
        assert {row["Names"][0].strip("/") for row in engine.containers({wire.KEEPER: mine})} == {
            f"rtb-world-{run}-{end}" for end in ("one", "stray", "kept")}
        cleaner = cleaning.Cleaning(engine, mine, cpus=20)
        removed, left = cleaner.remove("one")
        assert sorted(removed) == sorted(f"rtb-{kind}-{run}-one" for kind in ("world", "rt", "net")) and left == []
        assert there() == every("stray", "kept", "other", "none")
        removed, left = cleaner.sweep(lambda: {"kept"})
        assert sorted(removed) == sorted(f"rtb-{kind}-{run}-stray" for kind in ("world", "rt", "net")) and left == []
        assert there() == every("kept", "other", "none")
        engine.place(f"rtb-world-{run}-kept", cpus="1")
        where = "{{.HostConfig.CpusetCpus}}"
        assert docker_cli.docker("inspect", "-f", where, f"rtb-world-{run}-kept").strip() == "1"
        assert docker_cli.docker("inspect", "-f", where, f"rtb-world-{run}-other").strip() == ""
    finally:
        for kind, remove in (("container", ("rm", "-f")), ("volume", ("volume", "rm")), ("network", ("network", "rm"))):
            for name in made[kind]:
                docker_cli.docker(*remove, name, check=False)


class Readings:
    """The machine as the keeper's measuring reads it, stood in for: each container's CPU time and memory, the
    machine's own CPU time, memory and disk."""

    def __init__(self):
        self.used: dict[str, list[int]] = {}  # container -> [µs of CPU so far, bytes held]
        self.ticks = [0, 0]

    def cpu_times(self): return tuple(self.ticks)
    def memory_gb(self): return 122.0, 100.0
    def disk_free_gb(self): return 500.0
    def cgroup(self, container): return container if container in self.used else None
    def usage(self, cgroup): return tuple(self.used[cgroup]) if cgroup in self.used else None

    def second(self, machine_busy: float, **cpus: float) -> None:
        """One second passes: the machine was `machine_busy` CPUs busy, and each container named used its CPUs."""
        self.ticks = [self.ticks[0] + round(machine_busy * 100), self.ticks[1] + 20 * 100]
        for name, used in cpus.items():
            self.used[name.replace("_", "-")][0] += round(used * 1e6)


def test_the_keeper_measures_each_trial_by_its_containers_and_puts_each_where_its_part_runs(tmp_path, monkeypatch):
    """One trial with room, its world, robot and box running: each second the keeper is told what the world and the
    robot used (never the box, which is counted at its guarantee), and what other programs use of the machine, which
    is its busy CPUs less the trials' own. While the trial boots everything of it is put on the rest of the machine;
    once it is up its world is on the worlds' cores. A container that names a file is sampled into it, in the
    trial's folder under the keeper's."""
    from rtb.keeper import measuring

    sampled = []
    monkeypatch.setattr(measuring.cgsample, "sample", lambda ident, out: sampled.append((ident, out)))
    made = Machined(tmp_path)
    try:
        line = made.trial("t")
        assert "room" in said(line)
        docker, probe = Docker(), Readings()
        labelled(docker, "rtb-keeper-a", "t")
        docker.things["container"]["rtb-robot-t"]["robotaskbench.sample"] = "robot_cpu.jsonl"
        probe.used = {name: [0, 2**30] for name in docker.things["container"]}
        measure = measuring.Measuring(made.keeper, docker, tmp_path, "rtb-keeper-a", CORES, probe=probe,
                                      clock=iter(float(n) for n in range(100)).__next__)  # a second a look
        measure.look()
        for _ in range(20):
            probe.second(3.0, rtb_world_t=0.4, rtb_robot_t=0.1, rtb_box_t=0.5)
            measure.look()
        trial = made.keeper.trials["t"]
        assert (trial.boot.world_cpus, trial.boot.robot_cpus) == (pytest.approx(0.4), pytest.approx(0.1))
        assert trial.taken_gb == pytest.approx(3.0) and trial.boot.memory_gb == pytest.approx(2.0)
        assert measure.others == pytest.approx(2.0, abs=0.01), "3 CPUs busy, 1 of them the trial's"
        assert made.keeper.machine.others_cpus == pytest.approx(2.0, abs=0.01) and made.keeper.machine.free_gb == 100.0
        sets = made.keeper.layout()
        assert sorted(docker.placed) == [("rtb-box-t", placing.text(sets.rest)), ("rtb-robot-t", placing.text(sets.rest)),
                                         ("rtb-world-t", placing.text(sets.rest))], "booting: all of it on the rest"
        docker.placed.clear()
        assert said(line, {"say": "boot"}) == {"boot": True} and said(line, {"say": "up"}) == {"up": True}
        measure.place()  # as the keeper's door has it done the moment a trial comes up
        assert docker.placed == [("rtb-world-t", placing.text(sets.worlds))], "up: its world on the worlds' cores"
        for _ in range(200):  # the sampler's thread, just started
            if sampled:
                break
            threading.Event().wait(0.01)
        assert sampled == [("rtb-robot-t", str(tmp_path / "trials" / "t" / "robot_cpu.jsonl"))]
    finally:
        made.server.close()


REAL_ENSURE = client.ensure  # as the module is collected: a fast test's `keeper_here` stands in for it as it runs


def test_a_trees_keeper_running_for_another_cache_is_refused_at_once_naming_both(tmp_path, monkeypatch):
    """The same tree under another cache (`RTB_CACHE`) finds its keeper's name taken by one whose socket is in the
    other cache: no wait brings it here, so it is refused at once, naming both folders, and no void (`OtherCache`).
    Until 2 December 2026 it waited START_S for a socket that never came, and every trial was void three times (the
    review's B1). A keeper of its own cache that another process started a moment ago is still waited for, Docker
    asked once a RETRY_S meanwhile (until 2 December 2026, five times a second by every process that waited), and a
    Docker that does not say whose the name is in its time is asked again at the next try, not a failure."""
    sock = tmp_path / "docker.sock"
    sock.write_text("")
    theirs = tmp_path / "theirs" / "keeper" / client.ident()
    serving, asked = [str(theirs)], []

    def docker(*args, **kw):
        asked.append(args[0])
        if args[0] == "run":
            raise subprocess.CalledProcessError(125, ["docker", *args], stderr="docker: Error response from daemon: "
                                                f'Conflict. The container name "/{client.ident()}" is already in use')
        assert args[0] == "inspect", args
        return json.dumps(["-m", "rtb.keeper", serving[0], client.ident(), str(tmp_path)]) + "\n"

    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "mine"))
    monkeypatch.setattr(client.images, "ensure", lambda name: None)
    monkeypatch.setattr(client, "_docker_socket", lambda: str(sock))
    monkeypatch.setattr(client, "START_S", 0.6)
    monkeypatch.setattr(client.docker_cli, "docker", docker)
    said = f"runs for another cache, in {theirs}, and this process's is {client.folder()}"
    with pytest.raises(client.OtherCache, match=re.escape(said)):
        REAL_ENSURE()
    assert asked == ["run", "inspect"], asked
    serving[0], asked[:] = str(client.folder()), []
    with pytest.raises(NoAnswer, match="did not answer in 0.6 s"):
        REAL_ENSURE()
    assert asked == ["run", "inspect"], asked  # one try in 0.6 s
    serving[0], asked[:] = None, []

    def slow(*args, **kw):
        if args[0] == "inspect":
            asked.append("inspect")
            raise subprocess.TimeoutExpired(["docker", *args], kw.get("timeout"))
        return docker(*args, **kw)

    monkeypatch.setattr(client.docker_cli, "docker", slow)
    monkeypatch.setattr(client, "RETRY_S", 0.1)
    with pytest.raises(NoAnswer, match="did not answer in 0.6 s"):
        REAL_ENSURE()
    assert asked[:4] == ["run", "inspect", "run", "inspect"], asked


def test_empirical_solver_box_measurement_increases_safe_concurrency_while_keeping_never_bounds(tmp_path):
    """Keeper records per-trial solver box p95 CPUs & peak RAM in `measured.json`, replacing the fixed 1.0 CPU /
    2.0 GB guarantee on measured kinds (bounded by `BOX_CPU_FLOOR` / `BOX_MEM_FLOOR_GB` and `Share`), while `never`
    still enforces the full promised Share."""
    from rtb.keeper import placing, room
    from rtb.keeper.keeper import Keeper
    from rtb.keeper.kinds import Kinds
    from rtb.keeper.room import Ask, Share, Use
    from rtb.keeper.target import What

    kinds = Kinds(tmp_path)
    keeper = Keeper(kinds)
    cores = tuple(placing.Core((i,), 0, False) for i in range(20))
    machine = room.Machine(cores, others_cpus=0.0, memory_gb=64.0, free_gb=60.0, disk_free_gb=500.0, target=0.7)
    keeper.look(machine)

    unmeasured_ask = Ask("tb3 x1", Use(0.25, 0.25, 0.5, trials=1), boxes=(Share(cpus=1.0, memory_gb=2.0),))
    unmeasured_holds = room.holds(unmeasured_ask, [], machine)

    # Run one trial and record low LLM-waiting box usage (0.08 CPU, 0.35 GB RAM)
    assert keeper.admit("t1", unmeasured_ask)
    keeper.boot("t1")
    keeper.up("t1")
    for _ in range(5):
        keeper.measured("t1", world_cpus=0.25, robot_cpus=0.25, memory_gb=0.5, taken_gb=0.85,
                        box_cpus=0.08, box_memory_gb=0.35)
    assert keeper.ended("t1", What.COUNTED) is None
    keeper.gone("t1")

    # Reload from disk and verify empirical box_cpus / box_memory_gb persisted and raise safe concurrency
    reloaded = Kinds(tmp_path).use("tb3 x1")
    assert reloaded is not None and reloaded.box_cpus == pytest.approx(0.08) and reloaded.box_memory_gb == pytest.approx(0.35)
    measured_ask = Ask("tb3 x1", reloaded, boxes=(Share(cpus=1.0, memory_gb=2.0),))
    assert room.box_cpus(measured_ask) == pytest.approx(room.BOX_CPU_FLOOR)  # floored at 0.20, not 1.0
    assert room.box_memory(measured_ask) == pytest.approx(0.35)  # 0.35 GB, not 2.0 GB
    measured_holds = room.holds(measured_ask, [], machine)
    assert measured_holds > unmeasured_holds, (measured_holds, unmeasured_holds)

    # `never` still checks the full promised Share on a tiny machine
    tiny = room.Machine(cores[:1], others_cpus=0.0, memory_gb=1.5, free_gb=1.2)
    assert room.never(measured_ask, tiny) is not None


def test_persistent_slot_usage_follows_its_current_trial_only(machine):
    from rtb.keeper import measuring

    docker, probe = Docker(), Readings()
    for part in ("world", "robot"):
        docker.add("container", part, robotaskbench_keeper="mine", robotaskbench_slot="s", robotaskbench_part=part)
    probe.used = {name: [0, 2**30] for name in ("world", "robot")}
    measure = measuring.Measuring(machine.keeper, docker, machine.folder, "mine", CORES, probe=probe,
                                  clock=iter(range(100)).__next__)
    for name, used in (("first", .5), ("next", .25)):
        line = machine.trial(name, kind=name)
        assert "room" in said(line)
        assert said(line, {"say": "boot"}) == {"boot": True}
        assert said(line, {"say": "up", "slot": "s"}) == {"up": True}
        measure.look()
        probe.second(3., world=used, robot=.1)
        measure.look()
        assert said(line, {"say": "ended", "what": "counted"}) == {"ended": True}
        assert "removed" in said(line, {"say": "remove"})
        seen = machine.kinds.use(name)
        assert seen is not None
        assert (seen.world_cpus, seen.robot_cpus, seen.memory_gb) == (used, .1, 2.)
        probe.second(3., world=2.)  # prewarm in between must not enter the next trial's measurement


def test_solver_box_without_world_samples_is_not_zero_world_cpu(machine):
    line = machine.trial("orphan")
    assert "room" in said(line)
    assert "boot" in said(line, {"say": "boot"})
    assert "up" in said(line, {"say": "up"})
    machine.keeper.measured("orphan", world_cpus=0, robot_cpus=0, memory_gb=0, taken_gb=1, box_cpus=.2)
    assert "ended" in said(line, {"say": "ended", "what": "counted"})
    assert machine.kinds.use("camera") is None


def test_camera_cost_and_deadlines_learn_without_scoring_or_cpu_samples(machine):
    """The actual wire and room policy. An interrupted stream is neither a CPU stall nor clean recovery."""
    def sample(ident, what, draw=.12):
        line = machine.trial(ident)
        assert "room" in said(line)
        assert "boot" in said(line, {"say": "boot"}) and "up" in said(line, {"say": "up"})
        end = {"say": "ended", "what": what, "draw_s": draw}
        assert "ended" in said(line, end)
        assert "ended" in said(line, end)  # lost response, repeated request
        assert "removed" in said(line, {"say": "remove"})

    def fits(kind="camera", device="gpu:0"):
        return machine.ask({"op": "holds", "kind": kind, "use": CAMERA, "devices": [device]})["holds"]

    sample("disconnected", "camera_failed")
    assert fits()["count"] == 5  # 5 * .12 s/s, even with no cgroup sample
    loaded = kinds_file.Kinds(machine.folder)
    assert loaded.priced(room.Ask("camera", Use(**CAMERA), device="gpu:0")).use.draw_s == .12
    assert fits()["trials"] == 0
    sample("late", "camera_late")
    assert fits()["count"] == 1
    assert fits("different")["count"] > 1 and fits(device="gpu:1")["count"] > 1
    assert machine.keeper.target.share == target.START
    sample("lost", "camera_failed")
    assert fits()["count"] == 1
    sample("good", "counted")
    assert fits()["count"] == 2  # only one recovery step despite duplicate completion
    assert machine.kinds.use("camera") is None


@pytest.mark.parametrize("late", range(5))
def test_overlapping_successes_cannot_undo_a_camera_backoff(machine, late):
    keeper = machine.keeper
    ask = room.Ask("camera", Use(**CAMERA, draw_s=.08, trials=1), device="gpu:0")

    def run_batch(count, miss=None):
        ids = [f"{count}-{i}" for i in range(count)]
        for ident in ids:
            assert keeper.admit(ident, ask)
            assert keeper.boot(ident)
            keeper.up(ident)
        for i, ident in enumerate(ids):
            keeper.ended(ident, target.What.CAMERA_LATE if i == miss else target.What.COUNTED, .08)
            keeper.gone(ident)

    def capacity():
        priced = kinds_file.Kinds(machine.folder).priced(ask)
        return room.holds(priced, keeper.held(), keeper.machine)

    run_batch(5, late)
    assert capacity() == 4
    run_batch(4)
    assert capacity() == 5  # prove one increase at this limit, regardless of how many peers finished


def test_camera_recovery_requires_known_admission_even_after_restart_and_cost_expiry(tmp_path):
    ask = room.Ask("camera", Use(**CAMERA), device="gpu:0")
    # A partial observation cannot set either a price or an admission limit.
    incomplete = {"what": "camera_late", "draw_s": .9, "parallel": 2, "trial": "incomplete"}
    (tmp_path / kinds_file.FILE).write_text(json.dumps({"draw/gpu:0/camera": [incomplete]}))
    kinds = kinds_file.Kinds(tmp_path)
    assert kinds.priced(ask) == ask
    # A slow frame backs off. The completion of a peer from the same batch cannot undo it.
    for outcome in (target.What.CAMERA_LATE, target.What.COUNTED):
        kinds.add(ask.kind, None, device=ask.device, what=outcome, draw_s=.08, parallel=5)
    keeper = Keeper(kinds_file.Kinds(tmp_path))
    priced = keeper.kinds.priced(ask)
    assert (priced.camera_limit, priced.use.draw_s) == (4, .08)
    keeper.resume("already-running", priced)
    keeper.ended("already-running", target.What.COUNTED, .08)
    for _ in range(kinds_file.KEPT):
        keeper.kinds.add(ask.kind, None, device=ask.device, what=target.What.CAMERA_FAILED)
    assert kinds_file.Kinds(tmp_path).priced(ask).camera_limit == 4


def test_clean_gpu_measurements_allow_overlap_without_bypassing_backoff(machine):
    kinds = machine.kinds
    ask = room.Ask("rgbd", Use(**CAMERA, draw_s=.34), device="gpu:0")

    def capacity():
        return room.holds(kinds.priced(ask), [], machine.keeper.machine)

    assert capacity() == 1
    for device in ("gpu:0", "cpu"):
        kinds.add("rgbd", None, device=device, draw_s=.3431, what=target.What.COUNTED)
    assert capacity() == 2
    cpu = kinds.priced(room.Ask("rgbd", ask.use, device="cpu"))
    assert room.holds(cpu, [], machine.keeper.machine) == 1
    measured = kinds.priced(ask)
    unknown = room.Ask("other", ask.use, device="gpu:0")
    assert room.drawing(measured, [unknown, measured]) and room.drawing(unknown, [measured, unknown])
    kinds.add("rgbd", None, device=ask.device, draw_s=.3431, what=target.What.CAMERA_LATE, parallel=2)
    assert capacity() == 1
    kinds.add("rgbd", None, device=ask.device, draw_s=.3431, what=target.What.COUNTED, parallel=1)
    assert capacity() == 1  # a peer predating the miss cannot clear its limit
    kinds.add("rgbd", None, device=ask.device, draw_s=.3431, what=target.What.COUNTED, admitted_limit=1)
    assert capacity() == 2
    kinds.add("rgbd", None, device=ask.device, what=target.What.CAMERA_FAILED)
    assert capacity() == 1


def test_waiting_camera_rechecks_draw_cost_and_leaves_other_devices_alone(machine):
    """The first attempt discovers that even one camera consumes the device's entire budget."""
    use = {**CAMERA, "draw_s": .25}
    a, b = machine.trial("a", use=use), machine.trial("b", use=use)
    assert "room" in said(a) and "room" in said(b)
    assert "boot" in said(a, {"say": "boot"})
    b.send({"say": "boot"})
    with pytest.raises(TimeoutError):
        b.receive(.05)
    assert "up" in said(a, {"say": "up"})
    assert "boot" in said(b) and "up" in said(b, {"say": "up"})
    c = machine.trial("c", use=use)
    assert "waits" in said(c)
    assert "ended" in said(a, {"say": "ended", "what": "camera_failed", "draw_s": .68})
    assert "removed" in said(a, {"say": "remove"})
    assert "waits" in said(c)
    assert "removed" in said(b, {"say": "remove"})
    # Both "ended" and "removed" may change the reason given to the waiter.
    while "waits" in (update := said(c)):
        pass
    assert "room" in update
    other = machine.ask({"op": "holds", "kind": "other", "use": use, "devices": ["gpu:1"]})
    assert other["holds"]["count"] == 2
    assert machine.keeper.trials["c"].ask.use.draw_s == .68


def test_live_frames_defer_both_a_new_camera_and_an_already_reserved_boot(machine):
    from rtb.render.__main__ import report_frames

    use = {**CAMERA, "draw_s": .12}
    a, b = machine.trial("running", use=use), machine.trial("reserved", use=use)
    assert "room" in said(a) and "room" in said(b)
    assert said(a, {"say": "boot"})["boot"] and said(a, {"say": "up"})["up"]
    forecast = dict(op="holds", most=1, devices=["gpu:0"], kind="next", use=use)
    assert machine.ask(forecast)["holds"]["count"] == 1

    def report(share):
        report_frames(machine.folder / wire.SOCKET, "gpu:0", share)
        with machine.keeper.changed:
            assert machine.keeper.changed.wait_for(
                lambda: machine.keeper.status()["frame_share"] == {"gpu:0": share}, timeout=3)

    report(.68)
    assert machine.ask(forecast)["holds"]["count"] == 0
    assert machine.ask({**forecast, "devices": []})["holds"]["count"] == 1
    assert machine.ask({**forecast, "devices": ["gpu:1"]})["holds"]["count"] == 1
    # An inexpensive solo measurement cannot prove that a new mix fits.
    assert machine.ask({**forecast, "use": dict(use, draw_s=.04)})["holds"]["count"] == 0
    b.send({"say": "boot"})
    with pytest.raises(TimeoutError):
        b.receive(.05)
    c = machine.trial("next", use=use)
    assert "live camera" in said(c)["waits"]
    assert machine.states() == {"running": "Up", "reserved": "Admitted", "next": "Waiting"}
    machine.keeper.frames("gpu:0", .32)
    assert machine.ask(forecast)["holds"]["count"] == 0  # one low reading between busy seconds
    report(.32)
    assert said(b)["boot"] and "room" in said(c)
    # The third reservation's turn comes just as the second starts. Its frames aren't in that .32.
    now = [time.monotonic()]
    machine.keeper.clock = lambda: now[0]
    assert said(b, {"say": "up"})["up"]
    c.send({"say": "boot"})
    with pytest.raises(TimeoutError):
        c.receive(.05)
    now[0] += 3
    report(.79)
    with pytest.raises(TimeoutError):
        c.receive(.05)
    machine.keeper.frames("gpu:0", .40)
    report(.40)
    assert said(c)["boot"]
    assert not machine.kinds.seen
    for line in (a, b, c):
        assert "removed" in said(line, {"say": "remove"})


def test_frame_reports_expire_and_never_follow_a_camera_to_its_next_trial(machine):
    now = [10.]
    keeper = machine.keeper
    keeper.clock = lambda: now[0]
    ask = room.Ask("camera", Use(**CAMERA, draw_s=.2), device="gpu:0")
    keeper.resume("a", ask)
    keeper.frames("gpu:0", .93)
    keeper.frames("gpu:0", float("nan"))
    assert room.holds(ask, keeper.held(), keeper.machine) == 0
    now[0] += 3  # renderer stopped reporting
    assert room.holds(ask, keeper.held(), keeper.machine) == 2
    keeper.frames("gpu:0", .93)
    keeper.gone("a")
    now[0] += .1
    keeper.resume("b", ask)
    keeper.frames("gpu:0", .2)
    assert room.holds(ask, keeper.held(), keeper.machine) == 2


def test_unmeasured_camera_is_not_free():
    camera = kinds_file.unmeasured(kinds_file.Board(1, 1), 1, True)
    assert 0 < camera.draw_s <= room.DRAW_SHARE


def test_lightly_loaded_renderer_with_deadline_limit_yields_to_available_peer(machine):
    machine.kinds.add("camera", None, device="gpu:0", draw_s=.05, what=target.What.CAMERA_LATE)
    machine.kinds.add("camera", None, device="gpu:1", draw_s=.1)
    one = machine.trial("one")
    assert said(one)["room"]["device"] == "gpu:0"
    two = wire.connect(machine.folder / wire.SOCKET)
    two.send({"op": "trial", "id": "two", "kind": "camera", "use": CAMERA, "devices": ["gpu:1"]})
    assert said(two)["room"]["device"] == "gpu:1"
    three = wire.connect(machine.folder / wire.SOCKET)
    three.send({"op": "trial", "id": "three", "kind": "camera", "use": CAMERA, "devices": ["gpu:0", "gpu:1"]})
    assert said(three)["room"]["device"] == "gpu:1"


def test_lost_camera_completion_ack_is_idempotent_after_keeper_restart(machine):
    first = machine.keeper
    ask = room.Ask("camera", Use(**CAMERA), device="gpu:0")
    for ident, outcome in (("late", target.What.CAMERA_LATE), ("recovery", target.What.COUNTED)):
        assert first.admit(ident, ask)
        assert first.boot(ident)
        first.up(ident)
        first.ended(ident, outcome, .1)
        first.gone(ident)
    restarted = Keeper(kinds_file.Kinds(machine.folder))
    assert restarted.kinds.priced(ask).camera_limit == 2
    restarted.resume("recovery", ask)
    restarted.ended("recovery", target.What.COUNTED, .1)
    assert restarted.kinds.priced(ask).camera_limit == 2
    assert not restarted.status()["kinds"], "draw-only records are not measured CPU/memory trials"


@pytest.mark.parametrize("late", [0, 1, 2])
def test_mixed_renderer_backoff_survives_completion_order_and_restart(machine, late):
    """Three different streams cost less than the draw budget. Even one late stream must prevent a repeat."""
    from itertools import permutations

    kinds = ("bimanual", "head", "rover")
    use = {**CAMERA, "draw_s": .1}
    lines = [machine.trial(name, kind=name, use=use) for name in kinds]
    for line in lines:
        assert "room" in said(line)
        assert "boot" in said(line, {"say": "boot"})
        assert "up" in said(line, {"say": "up"})
    for i, line in enumerate(lines):
        outcome = "camera_late" if i == late else "counted"
        assert "ended" in said(line, {"say": "ended", "what": outcome, "draw_s": .1})
        assert "removed" in said(line, {"say": "remove"})

    def request(kind, device="gpu:0"):
        return {"kind": kind, "devices": [device], "use": use}

    def room_for(order):
        *beside, last = order
        return machine.ask({"op": "holds", **last, "beside": beside, "most": 1})["holds"]["count"]

    for order in permutations(map(request, kinds)):
        assert room_for(order[:2]) == 1
        assert room_for(order) == 0
        assert room_for([*order[:2], request(kinds[late], "gpu:1")]) == 1
    assert room_for([request("unrelated")] * 3) == 1

    # The actual admission path and the capacity estimate must agree, including when the limited stream is first.
    first = machine.trial("repeat", kinds[late], use)
    second = machine.trial("peer", "other", use)
    for line in (first, second):
        assert "room" in said(line)
        assert "boot" in said(line, {"say": "boot"})
        assert "up" in said(line, {"say": "up"})
    third = machine.trial("third", "tiny", use)
    assert "waits" in said(third)
    assert "ended" in said(first, {"say": "ended", "what": "counted", "draw_s": .1})
    assert "removed" in said(first, {"say": "remove"})
    while "waits" in (update := said(third)):
        pass
    assert "room" in update
    priced = kinds_file.Kinds(machine.folder).priced(room.Ask(kinds[late], Use(**use), device="gpu:0"))
    assert priced.camera_limit == 3


def test_resumed_renderer_preserves_a_limit_but_cannot_claim_recovery(machine):
    kinds = machine.kinds
    kinds.add("heavy", None, device="gpu:0", draw_s=.1, what=target.What.CAMERA_LATE, parallel=3)
    keeper = Keeper(kinds_file.Kinds(machine.folder))
    heavy = room.Ask("heavy", Use(**CAMERA, draw_s=.1), device="gpu:0")
    other = room.Ask("other", heavy.use, device="gpu:0")
    keeper.resume("a", heavy)
    keeper.resume("b", other)
    assert room.holds(other, keeper.held(), machine.keeper.machine) == 0
    assert room.holds(other, keeper.asked(), machine.keeper.machine) == 0
    keeper.ended("a", target.What.COUNTED, .1)
    keeper.ended("b", target.What.CAMERA_LATE, .1)
    assert keeper.kinds.priced(heavy).camera_limit == 2
    assert keeper.kinds.seen["draw/gpu:0/other"][-1]["parallel"] == 2


def test_scene_forecast_and_admission_wait_without_reserving_the_device(machine):
    def camera(scene, devices=("gpu:0",)):
        return dict(kind=str(scene), devices=list(devices), use=CAMERA, gl_scene=scene)

    def trial(ident, scene):
        line = wire.connect(machine.folder / wire.SOCKET)
        line.send({"op": "trial", "id": ident, **camera(scene)})
        return line

    def holds(scene, **more):
        return machine.ask({"op": "holds", "most": 1, **camera(scene), **more})["holds"]

    # Include the worker's leases in transit, even before they reach admission.
    assert holds("office@4", beside=[camera("house@4")])["count"] == 0
    assert holds("office@4", beside=[camera(None)])["count"] == 0
    assert holds(None, beside=[camera("house@4")])["count"] == 0
    assert holds("house@4", beside=[camera("house@4")])["count"] == 1
    house = trial("house", "house@4")
    assert "room" in said(house)
    assert holds("house@4")["count"] == 1
    assert holds("house@2")["scene_wait"] == "gpu:0"
    assert holds("office@4", devices=["gpu:0", "gpu:1"])["count"] == 1
    assert holds(None)["count"] == 1
    assert said(house, {"say": "boot"})["boot"]
    assert holds("office@4")["count"] == 0
    assert said(house, {"say": "up"})["up"]
    office = trial("office", "office@4")
    assert "cold OpenGL" in said(office)["waits"]
    assert machine.states() == {"house": "Up", "office": "Waiting"}
    assert len(machine.keeper.held()) == 1
    assert holds(None)["count"] == 0  # a stream of later arrivals cannot starve the switch
    assert said(house, {"say": "remove"})["removed"]
    lived(office)


@pytest.mark.contract
def test_solver_scoped_box_budgets_isolate_heavy_light_and_unmeasured_solvers(tmp_path):
    """Empirical `box_cpus`/`box_memory_gb` are stored per solver (`box/<solver>`) so a heavy offline solver
    never reduces concurrency for a cloud-API solver, and a lightweight solver never under-reserves an unmeasured
    new solver. `box/` entries never leak into `Keeper.status()['kinds']`."""
    from rtb.keeper import kinds as kinds_file
    from rtb.keeper import room, target
    from rtb.keeper.keeper import Keeper
    from rtb.keeper.room import Ask, Share, Use

    cores = tuple(placing.Core((i,), 0, False) for i in range(16))
    host = room.Machine(cores, others_cpus=0.0, memory_gb=64.0, free_gb=60.0, disk_free_gb=500.0, target=0.7)
    kinds = kinds_file.Kinds(tmp_path)
    keeper = Keeper(kinds)
    keeper.look(host)

    share = Share(cpus=1.0, memory_gb=2.0)

    def run_trial(ident: str, kind: str, solver: str | None, box_cpu: float, box_mem: float) -> None:
        ask = Ask(kind, Use(0.25, 0.25, 0.5, trials=1), boxes=(share,), solver=solver)
        assert keeper.admit(ident, ask)
        keeper.boot(ident)
        keeper.up(ident)
        for _ in range(5):
            keeper.measured(ident, world_cpus=0.25, robot_cpus=0.25, memory_gb=0.5, taken_gb=0.5 + box_mem,
                            box_cpus=box_cpu, box_memory_gb=box_mem)
        assert keeper.ended(ident, target.What.COUNTED) is None
        keeper.gone(ident)

    # Heavy offline solver runs kind A (1.0 CPU, 1.8 GB); light cloud solver runs kind B (0.08 CPU, 0.35 GB)
    run_trial("t-heavy", "kind-a", "offline-heavy", box_cpu=0.95, box_mem=1.80)
    run_trial("t-cloud", "kind-b", "cloud-llm", box_cpu=0.08, box_mem=0.35)

    # Reload from disk and verify isolation on kind A
    reloaded = kinds_file.Kinds(tmp_path)
    kind_a = reloaded.use("kind-a")
    assert kind_a is not None

    # Cloud solver on kind A uses box/cloud-llm (0.20 floor, 0.35 GB), NOT offline-heavy's 0.95 CPU / 1.80 GB
    cloud_on_a = reloaded.priced(Ask("kind-a", kind_a, boxes=(share,), solver="cloud-llm"))
    heavy_on_a = reloaded.priced(Ask("kind-a", kind_a, boxes=(share,), solver="offline-heavy"))
    fresh_on_a = reloaded.priced(Ask("kind-a", kind_a, boxes=(share,), solver="brand-new-solver"))
    assert room.box_cpus(cloud_on_a) == pytest.approx(room.BOX_CPU_FLOOR)
    assert room.box_memory(cloud_on_a) == pytest.approx(0.35)
    assert room.box_cpus(heavy_on_a) == pytest.approx(0.95)
    assert room.box_memory(heavy_on_a) == pytest.approx(1.80)
    # Unmeasured solver safely falls back to full promised Share (1.0 CPU, 2.0 GB)
    assert room.box_cpus(fresh_on_a) == pytest.approx(1.0)
    assert room.box_memory(fresh_on_a) == pytest.approx(2.0)
    assert room.holds(cloud_on_a, [], host) > room.holds(heavy_on_a, [], host)

    # Cloud solver ALSO gets its measured box budget immediately on an unmeasured cold world (trials=0)
    cloud_cold = reloaded.priced(Ask("kind-unseen", Use(0.5, 0.25, 1.0, trials=0), boxes=(share,), solver="cloud-llm"))
    assert room.box_cpus(cloud_cold) == pytest.approx(room.BOX_CPU_FLOOR)
    assert room.box_memory(cloud_cold) == pytest.approx(0.35)

    # Per-box scaling: a 1-box measurement (0.30 CPU, 0.50 GB) scales by len(ask.boxes) on a 3-box ask
    run_trial("t-scale", "kind-b", "scaled-agent", box_cpu=0.30, box_mem=0.50)
    reloaded = kinds_file.Kinds(tmp_path)
    three_box = reloaded.priced(Ask("kind-b", kind_a, boxes=(share, share, share), solver="scaled-agent"))
    assert room.box_cpus(three_box) == pytest.approx(0.90)
    assert room.box_memory(three_box) == pytest.approx(1.50)

    # Solver.box_key() hashes image/command/env/share so same-named solvers with different commands never collide
    from rtb.box.solver import Solver, box_key

    s_idle = Solver(name="my-agent", command=["python3", "idle.py"])
    s_heavy = Solver(name="my-agent", command=["python3", "heavy.py"])
    s_env = Solver(name="my-agent", command=["python3", "heavy.py"], env={"MODEL": "opus"})
    assert len({s_idle.box_key(), s_heavy.box_key(), s_env.box_key()}) == 3
    assert box_key([s_heavy, s_idle]) == box_key([s_idle, s_heavy])
    assert box_key([]) is None

    # `box/` keys never leak into `Keeper.status()["kinds"]`
    assert not any(k.startswith("box/") for k in keeper.status()["kinds"])


@pytest.mark.contract
def test_calibrated_non_gl_cameras_scale_by_host_resources_and_sharded_gpu(tmp_path):
    """Calibrated non-GL (sharded Filament) cameras use `MEASURED_FRAME_MARGIN` in `frame_wait`, scale concurrent
    boots by spare `sets.rest` CPU cores (`BOOT_CPU_FLOOR`, no hardcoded boot cap) and `pending_draw`, and allow
    distinct calibrated worlds to exceed single-thread `MEASURED_DRAW_SHARE` statically while keeping same-kind,
    classic `gl_scene`, unmeasured, and post-`camera_late` bounds strict."""
    from rtb.keeper import kinds as kinds_file
    from rtb.keeper import room, target
    from rtb.keeper.keeper import BOOT_CPU_FLOOR, Keeper
    from rtb.keeper.room import Ask, Held, Use

    # Spark-shaped machine: 10 fast cores + 8 slow cores -> len(sets.rest) == 8 when worlds fit on fast cores
    host_spark = room.Machine(CORES, others_cpus=0.0, memory_gb=120.0, free_gb=100.0, disk_free_gb=500.0, target=0.75)
    # Small homogeneous host: 4 rank-0 cores -> len(sets.rest) == BOOT_CORES (2)
    small_cores = tuple(placing.Core((i,), 0, False) for i in range(4))
    host_small = room.Machine(small_cores, others_cpus=0.0, memory_gb=32.0, free_gb=28.0, disk_free_gb=200.0,
                              target=0.75)

    kinds = kinds_file.Kinds(tmp_path)
    # Calibrate kind "fil" cleanly at 0.04 s/s with boot_cpus=0.0 (fast boot missed 1 Hz poller -> hits BOOT_CPU_FLOOR)
    kinds.add("fil", Use(0.15, 0.05, 0.8, boot_cpus=0.0), device="gpu:0", draw_s=0.04, what=target.What.COUNTED)
    kinds.add("late", Use(0.15, 0.05, 0.8, boot_cpus=0.0), device="gpu:0", draw_s=0.04, what=target.What.CAMERA_LATE)
    for idx in range(20):
        kinds.add(f"world-{idx}", Use(0.15, 0.05, 0.8), device="gpu:0", draw_s=0.05, what=target.What.COUNTED)
    keeper = Keeper(kinds)
    keeper.look(host_spark)

    ask_fil = kinds.priced(Ask("fil", kinds.use("fil"), device="gpu:0"))
    ask_uncal = kinds.priced(Ask("uncal", Use(0.15, 0.05, 0.8, draw_s=0.04), device="gpu:0"))
    ask_late = kinds.priced(Ask("late", kinds.use("late"), device="gpu:0"))
    ask_gl = kinds.priced(Ask("fil", kinds.use("fil"), device="gpu:0", gl_scene="house@4"))
    assert ask_fil.draw_measured and not ask_uncal.draw_measured and not ask_late.draw_measured

    # Sharded GPU static drawing: 20 distinct calibrated non-GL worlds (sum 1.00 > 0.75) fit statically;
    # 20 copies of the same kind (1.00 > 0.75) or classic gl_scene cross-kind sum still block!
    distinct = [kinds.priced(Ask(f"world-{idx}", kinds.use(f"world-{idx}"), device="gpu:0")) for idx in range(20)]
    assert room.drawing(distinct[-1], distinct) is None
    assert room.drawing(distinct[0], [distinct[0]] * 16) is not None  # 16 * 0.05 = 0.80 > 0.75 same kind
    gl_distinct = [Ask(f"world-{idx}", Use(0.15, 0.05, 0.8, draw_s=0.05), device="gpu:0",
                       gl_scene=f"w{idx}@4", draw_measured=True) for idx in range(16)]
    assert room.drawing(gl_distinct[-1], gl_distinct) is not None  # classic GL serializes across kinds

    def try_boot(k: Keeper, ident: str) -> bool:
        """Check whether `k.boot(ident)` enters `Booting` immediately without waiting."""
        seen = 0

        def stop() -> bool:
            nonlocal seen
            seen += 1
            return seen > 1

        return k.boot(ident, stop=stop)

    # Live frame_share = 0.55: calibrated camera fits (0.55 + 0.05 = 0.60 <= 0.75);
    # unmeasured and post-late cameras STILL wait (0.55 + 0.30 = 0.85 > 0.75)!
    busy_held = [Held(ask_fil, frame_share=0.55)]
    assert room.frame_wait(ask_fil, busy_held) is None
    assert room.frame_wait(ask_uncal, busy_held) is not None
    assert room.frame_wait(ask_late, busy_held) is not None
    assert room.frame_wait(ask_fil, [Held(ask_fil, frame_share=0.72)]) is not None

    # Spark host (8 slow rest cores, BOOT_CPU_FLOOR=1.0): 8 calibrated trials boot concurrently, 9th waits!
    cap_spark = int(8 // BOOT_CPU_FLOOR)
    for i in range(cap_spark + 1):
        assert keeper.admit(f"f{i}", ask_fil)
    for i in range(cap_spark):
        assert try_boot(keeper, f"f{i}")
    assert not try_boot(keeper, f"f{cap_spark}")
    for i in range(cap_spark + 1):
        keeper.gone(f"f{i}")

    # Small host (2 rest cores): only 2 calibrated trials boot concurrently, 3rd waits — adapts to host CPUs!
    small_keeper = Keeper(kinds)
    small_keeper.look(host_small)
    cap_small = int(room.BOOT_CORES // BOOT_CPU_FLOOR)
    for i in range(cap_small + 1):
        assert small_keeper.admit(f"s{i}", ask_fil)
    for i in range(cap_small):
        assert try_boot(small_keeper, f"s{i}")
    assert not try_boot(small_keeper, f"s{cap_small}")

    # Unmeasured and classic gl_scene cameras STILL serialize 1-at-a-time on the device
    assert keeper.admit("u0", ask_uncal) and keeper.admit("f_after_u", ask_fil)
    assert try_boot(keeper, "u0")
    assert not try_boot(keeper, "f_after_u"), "calibrated trial must not boot in parallel with an unmeasured camera"
    keeper.gone("u0")
    keeper.gone("f_after_u")

    assert keeper.admit("gl0", ask_gl) and keeper.admit("f_after_gl", ask_fil)
    assert try_boot(keeper, "gl0")
    assert not try_boot(keeper, "f_after_gl"), "calibrated trial must not boot in parallel with a classic gl_scene camera"
    keeper.gone("gl0")
    keeper.gone("f_after_gl")

    # Live frame_share + pending_draw smoothly shrinks boot wave size near MEASURED_DRAW_SHARE
    now = [100.0]
    keeper.clock = lambda: now[0]
    assert keeper.admit("live", ask_fil) and try_boot(keeper, "live")
    keeper.up("live")
    now[0] += 3.0  # past FRAME_FRESH_S
    keeper.frames("gpu:0", 0.65)
    keeper.frames("gpu:0", 0.65)
    assert keeper.admit("b1", ask_fil) and keeper.admit("b2", ask_fil) and keeper.admit("b3", ask_fil)
    assert try_boot(keeper, "b1")
    assert try_boot(keeper, "b2")
    assert not try_boot(keeper, "b3")


@pytest.mark.contract
def test_live_active_cpu_expands_world_layout_and_curbs_overadmission(tmp_path):
    """Sustained live CPU above idle calibration expands `layout().worlds` off the fast cores and feeds back into
    `room.fits()` before trials finish, while brief blips (< LIVE_CPU_SAMPLES or single-second spikes) do not."""
    from rtb.keeper.keeper import LIVE_CPU_SAMPLES, Keeper
    from rtb.keeper.kinds import Kinds
    from rtb.keeper.room import Ask, Machine, Share, Use, fits

    kinds = Kinds(tmp_path)
    kinds.add("so101-idle", Use(world_cpus=0.25, robot_cpus=0.05, memory_gb=1.0, box_cpus=0.10, box_memory_gb=0.5),
              what=target.What.COUNTED, trial="seed0", solver="claude-code", boxes=1)
    keeper = Keeper(kinds)
    host = Machine(CORES, others_cpus=0.0, memory_gb=128.0, free_gb=120.0, disk_free_gb=500.0, target=0.95)
    keeper.look(host)

    # Historical idle calibration: 0.25 world_cpus -> 10 trials total 2.5 (2.5 * 1.75 = 4.375 <= 10 fast cores).
    idle = kinds.priced(Ask(kind="so101-idle", use=Use(world_cpus=0.25, robot_cpus=0.05, memory_gb=1.0),
                            boxes=(Share(cpus=1.0, memory_gb=2.0),), solver="claude-code"))
    for i in range(10):
        ident = f"t{i}"
        assert keeper.admit(ident, idle)
        assert keeper.boot(ident)
        keeper.up(ident)

    assert keeper.layout().worlds == FAST

    # Single 1-second spike + 9 quiet seconds: median stays at 0.25, so fast-core pinning holds.
    for i in range(10):
        keeper.measured(f"t{i}", world_cpus=2.5, robot_cpus=0.05, memory_gb=1.0, taken_gb=1.0, box_cpus=0.10)
        for _ in range(LIVE_CPU_SAMPLES - 1):
            keeper.measured(f"t{i}", world_cpus=0.25, robot_cpus=0.05, memory_gb=1.0, taken_gb=1.0, box_cpus=0.10)
    assert keeper.layout().worlds == FAST

    # Sustained active load (0.70 world_cpus -> 10 trials = 7.0; 7.0 * 1.75 = 12.25 > 10 fast cores):
    # layout expands onto spare slow cores and room.fits() immediately sees the higher live CPU load.
    for _ in range(LIVE_CPU_SAMPLES):
        for i in range(10):
            keeper.measured(f"t{i}", world_cpus=0.70, robot_cpus=0.15, memory_gb=1.0, taken_gb=1.0, box_cpus=0.10)
    expanded = keeper.layout()
    assert set(FAST) < set(expanded.worlds), f"expected worlds to expand onto slow cores, got {expanded.worlds}"
    assert set(expanded.worlds).isdisjoint(expanded.rest)

    # Live pricing in held() now sums 7.0 world_cpus + 1.5 robot_cpus + 1.0 box_cpus = 9.5 CPUs,
    # so a large arrival that would have fit under idle priors (4.0 CPUs) is refused by live load.
    big = Ask(kind="heavy", use=Use(world_cpus=4.0, robot_cpus=1.0, memory_gb=2.0))
    assert fits(big, keeper.held(), keeper.machine) is not None
