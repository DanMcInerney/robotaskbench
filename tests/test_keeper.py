"""The keeper (rtb/keeper), spoken to by its own wire on a made-up machine: who has room, where each trial runs, what
its end teaches, and that no live trial is lost. The machine is a DGX Spark's shape: ten fast cores and ten slow, two
of which take the GPU's interrupts."""

from __future__ import annotations

import dataclasses
import json
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from rtb.hosts.room import NoAnswer, NoRoom
from rtb.keeper import client
from rtb.keeper import kinds as kinds_file
from rtb.keeper import placing, room, target, wire
from rtb.keeper.keeper import BOOT_CPUS, LIVE_CPU_SAMPLES, NOTHING, Keeper
from rtb.keeper.room import Machine, Use
from rtb.keeper.serve import Server

FAST, SLOW, INTERRUPTS = (5, 6, 7, 8, 9, 15, 16, 17, 18, 19), (0, 1, 2, 3, 4, 10, 11, 12, 13, 14), (0, 12)
CORES = tuple([placing.Core((cpu,), 0) for cpu in FAST] + [placing.Core((cpu,), 1, cpu in INTERRUPTS) for cpu in SLOW])
CAMERA = {"world_cpus": 0.41, "robot_cpus": 0.07, "memory_gb": 1.8}  # a camera trial, as one was measured
BOX = {"cpus": 1.0, "memory_gb": 2.0}


class Machined:
    """A keeper on a machine of 20 CPUs and 122 GB with `free_gb` free, its door in `folder`. `removed` is each trial
    whose things it was asked to remove. Not `looked`, its door opens before its first look at the machine, as in its
    container."""
    def __init__(self, folder: Path, free_gb: float = 110.0, looked: bool = True):
        self.folder, self.removed, self.free_gb = folder, [], free_gb
        self.kinds = kinds_file.Kinds(folder)
        self.keeper = Keeper(self.kinds)
        if looked:
            self.look()
        self.server = Server(self.keeper, folder, self._remove, self.kinds.use_of, lambda trial, caps, exact: {})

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

    def trial(self, ident: str, kind: str = "camera", use: dict | None = CAMERA, boxes=(BOX,), **more) -> wire.Line:
        line = wire.connect(self.folder / wire.SOCKET)
        line.send({"op": "trial", "id": ident, "kind": kind, "use": use, "boxes": list(boxes), "devices": ["gpu:0"],
                   **more})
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


def booted(line: wire.Line) -> wire.Line:
    """A trial that had room, and starts its boot."""
    assert "room" in said(line)
    assert said(line, {"say": "boot"}) == {"boot": True}
    return line


def up(line: wire.Line) -> wire.Line:
    booted(line)
    assert said(line, {"say": "up"}) == {"up": True}
    return line


def over(line: wire.Line, what: str = "counted", **more) -> None:
    """The end of a trial that was up, and its removal."""
    assert said(line, {"say": "ended", "what": what, **more}) == {"ended": True}
    assert "removed" in said(line, {"say": "remove"})


def heavy(machine: Machined, ident: str) -> wire.Line:
    """A trial beside which the machine's target has no room for another like it."""
    machine.keeper.kinds.add("heavy", Use(world_cpus=4.0, robot_cpus=3.0, memory_gb=1.8))
    return up(machine.trial(ident, kind="heavy"))


def until(done, wait_s: float = 5.0) -> None:
    deadline = time.monotonic() + wait_s
    while not done():
        assert time.monotonic() < deadline, "not in time"
        time.sleep(0.01)


# --------------------------------------------------------------------------------------------------------------- room
def test_trials_have_room_by_what_their_kind_uses_and_the_rest_wait_their_turn_and_say_why(machine):
    """Ten camera trials with a CPU for each solver have room. The eleventh waits and says why, and nobody, however
    small, passes it."""
    lines = {n: machine.trial(f"t{n}") for n in range(10)}
    for line in lines.values():
        assert "room" in said(line)
    sets = machine.ask({"op": "status"})["layout"]
    assert set(sets["worlds"]) <= set(FAST) and len(sets["worlds"]) == 7 and len(sets["rest"]) == 11
    assert not set(INTERRUPTS) & {*sets["worlds"], *sets["rest"]} and sets["interrupts"] == list(INTERRUPTS)
    eleventh = machine.trial("t10")
    why = said(eleventh)["waits"]
    assert "the worlds would use 4.51 CPUs at their busiest and share 6" in why, why
    small = {"op": "holds", "kind": "small", "use": {"world_cpus": 0.01, "robot_cpus": 0.0, "memory_gb": 0.1}}
    assert machine.ask(small)["holds"]["count"] == 0, "one more stands behind the eleventh, which has its room first"
    twelfth = machine.trial("t11")
    assert "waits" in said(twelfth)
    assert said(lines[0], {"say": "remove"})["removed"] == ["rtb-world-t0"]
    assert "room" in said(eleventh)
    time.sleep(0.3)
    assert machine.states()["t11"] == "Waiting", "the one that asked later still waits"


def test_the_keeper_says_why_a_waiting_run_gets_no_more_of_a_kind_until_all_it_wants_fits(machine):
    """A run asks how many more fit before it starts any, so only this answer says what it waits for."""
    huge = {"op": "holds", "kind": "huge", "use": {"world_cpus": 0.1, "robot_cpus": 0.0, "memory_gb": 40.0}}
    held_back = lambda: machine.ask({"op": "status"})["held_back"]  # noqa: E731
    assert held_back() == {}
    told = machine.ask({**huge, "most": 9})["holds"]
    assert told["count"] < 9 and held_back() == {"huge": told["why"]} and "GB" in told["why"]
    assert machine.ask({**huge, "most": told["count"]})["holds"]["count"] == told["count"] and held_back() == {}
    machine.ask({**huge, "most": 9})
    machine.keeper.clock = lambda: time.monotonic() + 60
    assert held_back() == {}, "a minute later no run asks for it any more"


def test_a_trial_whose_owner_goes_is_removed_whatever_it_was_doing_and_its_room_is_free(machine):
    """One that was up, one that had started nothing, and one that only waited."""
    lines = [up(machine.trial("t0")), *(machine.trial(f"t{n}") for n in range(1, 10))]
    assert all("room" in said(line) for line in lines[1:])
    waiting = machine.trial("late")
    assert "waits" in said(waiting)
    lines[0].close()
    lines[1].close()
    assert "room" in said(waiting)
    waiting.close()
    # Each connection has its own cleanup thread. Either t0 or t1 can free the slot for late.
    until(lambda: {"late", "t0", "t1"}.isdisjoint(machine.states()))
    assert sorted(machine.removed) == ["late", "t0", "t1"], machine.removed
    assert sorted(machine.states()) == [f"t{n}" for n in range(2, 10)]


def test_a_kind_never_seen_is_counted_at_the_most_it_can_use_until_its_first_trial_is_measured(machine):
    """From three at once, by its board's limits, to eleven by what it used, which the keeper's file keeps."""
    board = {"world_cpus": 1.25, "robot_cpus": 2.0, "memory_gb": 7.2}
    asked = {"op": "holds", "kind": "new robot", "use": board, "boxes": [BOX]}
    assert machine.ask(asked)["holds"]["count"] == 3 and machine.ask(asked)["holds"]["trials"] == 0
    line = booted(machine.trial("first", kind="new robot", use=board))
    machine.keeper.measured("first", world_cpus=1.1, robot_cpus=0.6, memory_gb=1.5, taken_gb=1.5)  # its boot
    assert said(line, {"say": "up"}) == {"up": True}
    machine.keeper.measured("first", world_cpus=0.28, robot_cpus=0.05, memory_gb=1.6, taken_gb=1.7)
    over(line)
    known = machine.ask({**asked, "use": None})["holds"]
    assert known["trials"] == 1 and known["count"] == 11, known
    kept = kinds_file.Kinds(machine.folder).use("new robot")
    assert (kept.world_cpus, kept.robot_cpus, kept.memory_gb) == (0.28, 0.05, 1.6)


def test_kinds_never_seen_fit_whole_beside_each_other_and_only_measured_use_is_held_to_the_target(machine):
    """Three robots of four CPUs each start together, each at the most it may use. Where other programs use twelve
    CPUs, the second waits."""
    board = {"world_cpus": 1.1, "robot_cpus": 4.0, "memory_gb": 9.2}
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


def test_a_lone_trial_has_as_many_cores_as_its_robots_computer_and_never_one(machine):
    """Its programs wake together, though it was measured to use a tenth of a CPU."""
    machine.kinds.add("a robot", Use(world_cpus=0.45, robot_cpus=0.1, memory_gb=1.6))
    lone = machine.trial("lone", kind="a robot", use=None, boxes=(), cores=4.0)
    assert len(said(lone)["room"]["rest"]) >= 4


def test_a_trial_is_counted_at_what_it_used_in_all_but_its_busiest_seconds(machine):
    """One busy second in twenty is what the worlds' headroom is for; one in ten counts. Memory counts at its most."""
    for name, busy_every, world in (("steady", 20, 0.45), ("bursty", 10, 2.3)):
        line = up(machine.trial(name, kind=name, use={"world_cpus": 1.0, "robot_cpus": 1.0, "memory_gb": 4.0}))
        for second in range(200):
            burst = second % busy_every == 0
            machine.keeper.measured(name, world_cpus=2.3 if burst else 0.45, robot_cpus=0.1,
                                    memory_gb=3.0 if burst else 1.6, taken_gb=2.0)
        over(line)
        kept = kinds_file.Kinds(machine.folder).use(name)
        assert (kept.world_cpus, kept.robot_cpus, kept.memory_gb) == (world, 0.1, 3.0), (name, kept)


def test_a_trial_this_machine_could_never_hold_is_refused_at_once_and_any_other_starts_alone(machine):
    """Waiting would change nothing. A kind never run here is counted at a ceiling, not a need, so it starts alone to
    be measured."""
    for boxes, use, why in (([{"cpus": 30.0, "memory_gb": 2.0}], CAMERA, "guaranteed 30 CPUs"),
                            ([BOX], {**CAMERA, "memory_gb": 200.0}, "it needs 202.0 GB")):
        line = machine.trial("huge", kind="huge", use=use, boxes=boxes)
        answer = said(line)
        assert answer.get("never") is True and "this machine could never hold it" in answer["refused"], answer
        assert why in answer["refused"], answer
        assert machine.states() == {}
    match = {"world_cpus": 1.2, "robot_cpus": 8.0, "memory_gb": 9.6}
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
    """Each is read from its owner's environment, and a value that is no limit is refused before anything is asked."""
    use = Use(**CAMERA)
    keeper_here.kinds.add("camera", use)  # a kind measured here: what it uses is held to the target's share
    boxed, bare = client.Ask("camera", use, (room.Share(**BOX),)), client.Ask("camera", use)
    assert client.limits() == room.Limits() and client.holds(boxed)["count"] == 10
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
    until(lambda: not keeper_here.trials)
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
    """Several voids of one stall lower it once, a void of another cause never, and a trial that never ran teaches
    nothing, nor does one that left room for more: the target would climb out of reach of what lowers it."""
    def share() -> float:
        return machine.ask({"op": "status"})["target"]

    assert share() == target.START
    over(up(machine.trial("clean, and alone")))
    assert share() == target.START
    over(heavy(machine, "clean"))
    assert share() == target.START + target.CLIMB
    fell = pytest.approx((target.START + target.CLIMB) * target.BACK_OFF)
    over(up(machine.trial("stalled")), "machine")
    over(up(machine.trial("stalled with it")), "machine")
    over(up(machine.trial("unseen")), "other")
    over(heavy(machine, "clean, too soon"))
    never_ran = machine.trial("never ran")
    assert "room" in said(never_ran) and said(never_ran, {"say": "ended", "what": "machine"}) == {"ended": True}
    never_ran.close()
    assert share() == fell
    machine.keeper.clock = lambda: time.monotonic() + target.HOLD_S + 1
    before = share()
    over(heavy(machine, "clean again"))
    assert share() == pytest.approx(before + target.RISE)


def test_a_machines_next_keeper_starts_from_what_it_reached_and_never_under_the_start(tmp_path):
    def after(ends: list[str]) -> float:
        made = Machined(tmp_path)
        try:
            for n, what in enumerate(ends):
                over(heavy(made, f"{what} {time.monotonic()} {n}"), what)
            return made.ask({"op": "status"})["target"]
        finally:
            made.server.close()

    reached = after(["counted"] * 3)
    assert reached == pytest.approx(target.START + 3 * target.CLIMB) and after([]) == reached
    assert after(["machine"]) < target.START == after([])


def test_boots_go_together_while_what_they_use_fits_the_rest_of_the_machine(machine):
    """Never measured or not, a robot's boot takes a CPU and a half: five go together on the rest's eight."""
    new = {"world_cpus": 0.4, "robot_cpus": 0.3, "memory_gb": 1.8}
    lines = [machine.trial(f"t{n}", kind=f"new {n}", use=new, boxes=()) for n in range(6)]
    for line in lines:
        given = said(line)["room"]
    assert len(given["rest"]) == 8, given
    for line in lines[:5]:
        assert said(line, {"say": "boot"}) == {"boot": True}
    lines[5].send({"say": "boot"})
    with pytest.raises(TimeoutError):
        lines[5].receive(0.5)
    assert said(lines[0], {"say": "up"}) == {"up": True} and not machine.keeper.booting("t0")
    assert lines[5].receive(5.0) == {"boot": True}


def test_memory_holds_a_trial_back_by_what_the_trials_that_run_have_yet_to_take(tmp_path):
    """The machine still shows as free what nine trials were promised and have not taken."""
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


def test_what_solvers_use_is_counted_by_solver_and_never_below_what_a_new_one_was_promised(tmp_path):
    """A light solver's boxes take little room and a heavy one's more, in any world; one never measured takes its whole
    share. What a machine could never hold is told by the share, whatever was measured."""
    host = Machine(CORES, others_cpus=0.0, memory_gb=64.0, free_gb=60.0, disk_free_gb=500.0, target=0.7)
    keeper = Keeper(kinds_file.Kinds(tmp_path))
    keeper.look(host)
    share, use = room.Share(cpus=1.0, memory_gb=2.0), Use(0.25, 0.25, 0.5, trials=1)
    for solver, cpus, memory_gb in (("heavy", 0.95, 1.8), ("light", 0.08, 0.35)):
        assert keeper.admit(solver, room.Ask(f"by {solver}", use, boxes=(share,), solver=solver))
        assert keeper.boot(solver)
        keeper.up(solver)
        for _ in range(5):
            keeper.measured(solver, world_cpus=0.25, robot_cpus=0.25, memory_gb=0.5, taken_gb=0.5 + memory_gb,
                            box_cpus=cpus, box_memory_gb=memory_gb)
        assert keeper.ended(solver, target.What.COUNTED) is None
        keeper.gone(solver)
    kinds = kinds_file.Kinds(tmp_path)  # as another keeper reads them

    def boxes(solver: str, count: int = 1) -> room.Ask:
        return kinds.priced(room.Ask("by heavy", use, boxes=(share,) * count, solver=solver))

    held = {who: (room.box_cpus(boxes(who)), room.box_memory(boxes(who))) for who in ("light", "heavy", "new")}
    assert held["light"] == pytest.approx((room.BOX_CPU_FLOOR, 0.35))
    assert held["heavy"] == pytest.approx((0.95, 1.8)) and held["new"] == pytest.approx((1.0, 2.0))
    assert room.box_memory(boxes("light", 3)) == pytest.approx(3 * 0.35)
    assert room.holds(boxes("light"), [], host) > room.holds(boxes("heavy"), [], host)
    assert room.never(boxes("light"), Machine(CORES[:1], others_cpus=0.0, memory_gb=1.5, free_gb=1.2)) is not None
    assert set(keeper.status()["kinds"]) == {"by heavy", "by light"}


def test_solvers_of_one_name_that_run_differently_are_measured_apart():
    from rtb.box.solver import Solver, box_key

    idle, heavy, other = (Solver(name="mine", command=["python3", script], env=env)
                          for script, env in (("idle.py", {}), ("heavy.py", {}), ("heavy.py", {"MODEL": "opus"})))
    assert len({idle.box_key(), heavy.box_key(), other.box_key()}) == 3
    assert box_key([heavy, idle]) == box_key([idle, heavy]) and box_key([]) is None


def test_a_trial_whose_world_was_never_measured_teaches_nothing_of_its_kind(machine):
    line = up(machine.trial("unmeasured"))
    machine.keeper.measured("unmeasured", world_cpus=0, robot_cpus=0, memory_gb=0, taken_gb=1, box_cpus=.2)
    over(line)
    assert machine.kinds.use("camera") is None


# ----------------------------------------------------------------------------------- what trials use as they run
def test_solvers_that_use_more_than_they_did_leave_the_running_worlds_the_cores_they_need(tmp_path):
    """Fourteen trials start on what a light solver used before, and each then takes most of a CPU. The worlds keep
    their cores, and no other trial starts."""
    kinds = kinds_file.Kinds(tmp_path)
    kinds.add("arm", Use(world_cpus=0.35, robot_cpus=0.05, memory_gb=1.0, box_cpus=0.1, box_memory_gb=0.5),
              what=target.What.COUNTED, trial="seed0", solver="light", boxes=1)
    keeper = Keeper(kinds)
    keeper.look(Machine(CORES, others_cpus=0.0, memory_gb=128.0, free_gb=120.0, disk_free_gb=500.0, target=0.95))
    arm = room.Ask("arm", Use(0.35, 0.05, 1.0), boxes=(room.Share(**BOX),), solver="light")
    for i in range(14):
        assert keeper.admit(f"t{i}", arm) and keeper.boot(f"t{i}")
        keeper.up(f"t{i}")
    for _ in range(LIVE_CPU_SAMPLES):
        for i in range(14):
            keeper.measured(f"t{i}", world_cpus=0.35, robot_cpus=0.05, memory_gb=1.0, taken_gb=1.0, box_cpus=0.95)
    held = keeper.held()
    assert room.rest_cpus([h.ask for h in held]) == pytest.approx(14.0)  # what the boxes use, and the robots'
    sets = keeper.layout()
    assert (len(sets.worlds), len(sets.rest)) == (7, 11) and set(sets.worlds) <= set(FAST)
    assert room.fits(arm, held, keeper.machine) is not None


def test_a_kind_never_run_here_holds_others_up_only_until_it_is_seen_running(machine):
    """A robot whose computer has eight CPUs may use them all, so a second waits. It turns out to use a twentieth of
    one, so the second starts, and in another world it is counted at that."""
    keeper, kinds = machine.keeper, machine.kinds
    board = kinds_file.unmeasured(kinds_file.Board(8, 4), 1, True)
    ask = room.Ask("walker x1 in yard, camera", board, (room.Share(),), device="gpu:0", cores=8)
    assert keeper.admit("a", ask) and keeper.boot("a")
    keeper.up("a")
    assert room.fits(ask, keeper.held(), keeper.machine) is not None
    for _ in range(LIVE_CPU_SAMPLES):
        keeper.measured("a", world_cpus=.2, robot_cpus=.05, memory_gb=1, taken_gb=1, box_cpus=.1, box_memory_gb=.5)
    keeper.frames("gpu:0", .1)
    assert room.fits(ask, keeper.held(), keeper.machine) is None
    assert room.memory(keeper.held()[0].ask) < 4  # of the 9.6 GB it may take
    keeper.ended("a", target.What.COUNTED, draw_s=.05)
    said = dataclasses.asdict(board)
    house = kinds.use_of("walker x1 in house, no camera", said)
    assert (house.world_cpus, house.robot_cpus, house.memory_gb) == (board.world_cpus, .05, 1)
    assert kinds.use_of("walker x2 in house, no camera", said).robot_cpus == 8


def test_a_solver_never_run_here_takes_its_whole_share_only_until_it_is_seen_running(tmp_path):
    """Nor does one that uses nothing at all count as never measured."""
    keeper = Keeper(kinds_file.Kinds(tmp_path))
    keeper.look(Machine(CORES, others_cpus=0.0, memory_gb=128.0, free_gb=120.0, disk_free_gb=500.0, target=0.95))
    arm = room.Ask("arm", Use(0.3, 0.3, 1.0, trials=1), boxes=(room.Share(**BOX),), solver="new")
    first = room.holds(arm, [], keeper.machine)
    for i in range(first):
        assert keeper.admit(f"t{i}", arm) and keeper.boot(f"t{i}")
        keeper.up(f"t{i}")
    assert not keeper.admit("one more", arm, stop=lambda: True)
    for _ in range(LIVE_CPU_SAMPLES):
        for i in range(first):
            keeper.measured(f"t{i}", world_cpus=0.3, robot_cpus=0.3, memory_gb=1.0, taken_gb=1.0, box_memory_gb=0.1)
    held = keeper.held()
    assert room.rest_cpus([h.ask for h in held]) == pytest.approx(first * (0.3 + room.BOX_CPU_FLOOR))
    assert keeper.admit("one more", arm)
    keeper.ended("t0", target.What.COUNTED)
    priced = kinds_file.Kinds(tmp_path).priced(arm)
    assert room.box_cpus(priced) == room.BOX_CPU_FLOOR and room.box_memory(priced) == room.BOX_MEM_FLOOR_GB


def test_worlds_that_go_on_using_more_get_slow_cores_too_and_a_spike_moves_nothing(tmp_path):
    keeper = Keeper(kinds_file.Kinds(tmp_path))
    keeper.look(Machine(CORES, others_cpus=0.0, memory_gb=128.0, free_gb=120.0, disk_free_gb=500.0, target=0.95))
    idle = room.Ask("arm", Use(0.25, 0.05, 1.0, trials=1, box_cpus=0.1, box_memory_gb=0.5), boxes=(room.Share(**BOX),))
    trials = [f"t{i}" for i in range(10)]

    def runs(world_cpus: float, seconds: int) -> None:
        for _ in range(seconds):
            for ident in trials:
                keeper.measured(ident, world_cpus=world_cpus, robot_cpus=0.05, memory_gb=1, taken_gb=1, box_cpus=0.1)

    for ident in trials:
        assert keeper.admit(ident, idle) and keeper.boot(ident)
        keeper.up(ident)
    runs(2.5, 1)
    runs(0.25, LIVE_CPU_SAMPLES - 1)
    assert keeper.layout().worlds == FAST
    big = room.Ask("heavy", Use(world_cpus=8.0, robot_cpus=1.0, memory_gb=2.0))
    assert room.fits(big, keeper.held(), keeper.machine) is None
    runs(0.7, LIVE_CPU_SAMPLES)
    sets = keeper.layout()
    assert set(FAST) < set(sets.worlds) and set(sets.worlds).isdisjoint(sets.rest)
    assert room.fits(big, keeper.held(), keeper.machine) is not None


def test_the_worlds_have_the_fastest_cores_the_rest_what_they_need_and_nothing_a_gpus_interrupt_cpu():
    sets = placing.layout(CORES, 8.56)  # eight boxes guaranteed a CPU each, and their robots' use
    assert sets.rest == (1, 2, 3, 4, 5, 10, 11, 13, 14) and sets.worlds == (6, 7, 8, 9, 15, 16, 17, 18, 19)
    assert sets.interrupts == INTERRUPTS and not set(INTERRUPTS) & set(sets.watched)
    idle = placing.layout(CORES, 0.0)
    assert len(idle.rest) == 1 and len(idle.worlds) == 17, "with nothing asked the rest has one core"
    assert placing.text(sets.worlds) == "6-9,15-19" and placing.text((3,)) == "3"
    # The worlds keep to the ten fast cores while those have 1.75 times their use, and take the spare slow ones past it
    slow = {c for core in CORES if core.rank for c in core.cpus} - set(INTERRUPTS)
    assert placing.layout(CORES, 1.0, world_cpus=5.7).worlds == FAST
    spread = placing.layout(CORES, 1.0, world_cpus=5.8)
    assert set(spread.worlds) == {*FAST, *slow} - set(spread.rest) and len(spread.worlds) > len(FAST)
    # A few cores must have room to spare, and seven or more none
    assert [placing.cores_for(w) for w in (2.0, 4.0, 5.0, 7.0, 12.0)] == [3.5, 7.0, 7.0, 7.0, 12.0]
    threaded = (placing.Core((0, 4), 0, True), placing.Core((1, 5), 0), placing.Core((2, 6), 0), placing.Core((3, 7), 0))
    whole = placing.layout(threaded, 1.5)
    assert whole.rest == (1, 5) and whole.worlds == (2, 3, 6, 7), "a core's two threads are placed together"


# ------------------------------------------------------------------------------------- a trial's line is its life
class Owner:
    """A trial's owner (rtb/keeper/client.py), whose keeper is the one with its door in `folder`. `lines` is each line
    that keeper took."""

    def __init__(self, folder: Path, monkeypatch):
        from rtb.keeper import serve

        self.lines: list[wire.Line] = []
        monkeypatch.setattr(serve, "Line", lambda conn: self.lines.append(wire.Line(conn)) or self.lines[-1])
        monkeypatch.setattr(client, "ensure", lambda: folder / wire.SOCKET)
        monkeypatch.setattr(client, "ident", lambda: "rtb-keeper-test")
        monkeypatch.setattr(client, "HOLD_S", 0.05)

    def trial(self, ident: str) -> client.TrialLine:
        return client.TrialLine(ident, client.Ask("camera", Use(**CAMERA), (room.Share(**BOX),), ("gpu:0",)))

    def dies(self, made: Machined) -> None:
        """The keeper dies, and every line it held with it."""
        made.server.close()
        for line in self.lines:
            line.sock.shutdown(socket.SHUT_RDWR)
        until(lambda: made.server.lines == 0)


@pytest.mark.parametrize("answers", ["after its owner's next line", "before its owner's next line"])
def test_a_keeper_slower_to_answer_than_its_owner_waits_removes_nothing(machine, monkeypatch, answers):
    """The owner takes up a new line and says its word again. The line that it left still belongs to a live trial, so
    its end removes nothing."""
    owner, held_up, took = Owner(machine.folder, monkeypatch), threading.Event(), []
    monkeypatch.setattr(client, "ANSWER_S", 0.2)
    machine.server.place = lambda: held_up.wait(5)  # the first `up`'s placing, past its owner's wait

    def ensure() -> Path:
        took.append(1)
        if len(took) == 2:
            machine.server.place = lambda: None
            if answers.startswith("before"):
                held_up.set()
                time.sleep(0.3)  # the keeper answers the line given up on
        return machine.folder / wire.SOCKET

    monkeypatch.setattr(client, "ensure", ensure)
    line = owner.trial("t")
    line.boot()
    line.up()  # answered on the line taken up again
    held_up.set()
    until(lambda: machine.server.lines == 1)
    assert machine.states() == {"t": "Up"} and machine.removed == [] and (machine.folder / "trials" / "t").is_dir()
    line.ended(target.What.COUNTED)
    assert line.remove()[0] == ["rtb-world-t"] and machine.removed == ["t"]
    line.close()


@pytest.mark.parametrize("next_keeper", ["at once", "after a try that fails", "slow to start and to look"])
def test_a_keeper_that_dies_loses_no_trial(tmp_path, monkeypatch, next_keeper):
    """The owners take up their lines with the next keeper at once, whatever a try meets, each trial as it was. A slow
    one's first look at the machine may come after the time an owner waits for a keeper to start."""
    first, owner = Machined(tmp_path), Owner(tmp_path, monkeypatch)
    up, booting = owner.trial("up"), owner.trial("booting")
    up.boot()
    up.up()
    booting.boot()
    failures = [subprocess.TimeoutExpired(["docker", "inspect"], 20.0)] if next_keeper.startswith("after") else []
    slow = next_keeper.startswith("slow")
    monkeypatch.setattr(client, "START_S", 2.0 if slow else client.START_S)

    def ensure() -> Path:
        if failures:
            raise failures.pop()
        time.sleep(2.1 if slow else 0)
        return tmp_path / wire.SOCKET

    monkeypatch.setattr(client, "ensure", ensure)
    owner.dies(first)
    second = Machined(tmp_path, looked=not slow)
    try:
        second.server.adopt({"up", "booting"})
        until(lambda: not second.server.waited_for())  # the owners are at its door
        if slow:
            time.sleep(1.2)  # an owner waits for room a second at a time: one such wait ends first
            second.look()
        assert second.states() == {"up": "Up", "booting": "Booting"} and second.removed == []
        booting.up()
        for line in (up, booting):
            line.ended(target.What.COUNTED)
            assert line.remove()[0]
            line.close()
        assert sorted(second.removed) == ["booting", "up"]
    finally:
        second.server.close()


def test_trials_found_with_no_line_are_the_keepers_to_remove_once_their_owners_have_had_their_time(machine):
    """One whose owner comes back is its owner's again; the other is an orphan."""
    machine.server.adopt({"kept", "left"}, now=100.0)
    line = machine.trial("kept", resume=True)
    assert "room" in said(line)
    assert machine.server.orphans(now=101.0) == set()
    assert machine.server.orphans(now=100.0 + 10_000) == {"left"} and machine.server.orphans(now=100.0 + 10_000) == set()


def test_a_move_that_fails_in_the_keeper_is_refused_and_the_trial_stays(machine):
    """A log that a full disk refuses, a world that can't be placed: only a trial's line says that its owner is gone. A
    move said again is answered as done, and made once."""
    def say(text: str) -> None:
        if "is up" in text:
            raise OSError(28, "No space left on device")

    machine.server.say = say
    line = up(machine.trial("t"))  # a log that cannot be written decides nothing

    def place() -> None:
        raise OSError("Docker did not answer")

    machine.server.place = place
    assert said(line, {"say": "up"}) == {"refused": "OSError: Docker did not answer"}
    assert said(line, {"say": "ended", "what": "counted"}) == {"ended": True} and machine.removed == []
    moved = machine.keeper.target
    assert said(line, {"say": "ended", "what": "counted"}) == {"ended": True} and machine.keeper.target == moved
    assert "removed" in said(line, {"say": "remove"}) and machine.removed == ["t"]


def test_a_failure_of_the_keepers_own_ends_a_line_and_removes_no_trial_its_owner_takes_it_up_again(machine):
    """The line is refused, and the trial waits for its owner's next one."""
    first = booted(machine.trial("t"))
    use_of = machine.server.use_of

    def unreadable(kind: str, use: dict | None) -> Use:
        raise OSError(5, "Input/output error")

    machine.server.use_of = unreadable
    again = machine.trial("t", resume=True, booting=True)
    assert said(again) == {"refused": "OSError: [Errno 5] Input/output error"}
    again.close()
    first.close()  # the line its owner left for the one refused: no longer the trial's
    until(lambda: machine.server.lines == 0)
    assert machine.removed == [] and machine.states() == {"t": "Booting"} and machine.server.waited_for() == {"t"}
    machine.server.use_of = use_of
    last = machine.trial("t", resume=True, booting=True)
    assert "room" in said(last) and machine.server.waited_for() == set()
    assert said(last, {"say": "up"}) == {"up": True} and machine.states() == {"t": "Up"}
    assert "removed" in said(last, {"say": "remove"}) and machine.removed == ["t"]


def test_a_trial_the_keeper_does_not_hold_is_placed_by_nobody_until_its_owner_is_back(tmp_path):
    """Its containers stay where they run, and are not moved by a layout that doesn't count them."""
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
        line = made.trial("t", resume=True)
        assert "room" in said(line)
        measure.look()
        rest, worlds = placing.text(made.keeper.layout().rest), placing.text(made.keeper.layout().worlds)
        assert sorted(docker.placed) == [("rtb-box-t", rest), ("rtb-robot-t", rest), ("rtb-world-t", worlds)]
        line.close()
    finally:
        made.server.close()


def test_a_keeper_ends_only_with_no_line_open_and_no_trial_held_and_takes_no_line_as_it_ends(machine):
    """A connection that comes as it ends is refused, and its asker starts the next keeper."""
    line = machine.trial("t")
    assert "room" in said(line)
    assert not machine.server.close_if_idle(0.0)
    assert said(line, {"say": "boot"}) == {"boot": True} and "removed" in said(line, {"say": "remove"})
    line.close()
    until(lambda: machine.server.lines == 0)
    assert machine.server.close_if_idle(0.0)
    with pytest.raises(OSError):
        wire.connect(machine.folder / wire.SOCKET)


REAL_ENSURE = client.ensure  # as the module is collected: a fast test's `keeper_here` stands in for it as it runs


def test_a_trees_keeper_running_for_another_cache_is_refused_at_once_naming_both(tmp_path, monkeypatch):
    """The same tree under another `RTB_CACHE`: its keeper's socket never comes here. One of this cache that another
    process has just started is waited for, though Docker doesn't say in time whose it is."""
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
    serving[0] = str(client.folder())
    with pytest.raises(NoAnswer, match="did not answer in 0.6 s"):
        REAL_ENSURE()

    def slow(*args, **kw):
        if args[0] == "inspect":
            raise subprocess.TimeoutExpired(["docker", *args], kw.get("timeout"))
        return docker(*args, **kw)

    monkeypatch.setattr(client.docker_cli, "docker", slow)
    with pytest.raises(NoAnswer, match="did not answer in 0.6 s"):
        REAL_ENSURE()


# ------------------------------------------------------------------------------------------------ the file of the kinds
def test_two_keepers_adding_to_one_machines_kinds_at_once_lose_nothing(tmp_path):
    keepers = [kinds_file.Kinds(tmp_path) for _ in range(2)]

    def adds(kinds: kinds_file.Kinds, name: str) -> None:
        for n in range(8):
            assert kinds.add("camera", Use(**CAMERA), trial=f"{name}{n}") is None

    threads = [threading.Thread(target=adds, args=(kinds, name)) for kinds, name in zip(keepers, "ab")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    kinds = kinds_file.Kinds(tmp_path)
    assert kinds.use("camera").trials == 16
    assert kinds.add("camera", Use(**CAMERA), trial="a0") is None and kinds.use("camera").trials == 16, "said again"
    assert {path.name for path in tmp_path.iterdir()} == {kinds_file.FILE, "measured.lock"}


@pytest.mark.parametrize("failure", ["lock", "publish"])
def test_a_full_disk_leaves_the_file_whole_and_the_keeper_what_it_measured(tmp_path, monkeypatch, failure):
    from rtb.hosts import machine

    kinds = kinds_file.Kinds(tmp_path)
    assert kinds.add("camera", Use(**CAMERA), trial="first") is None

    def fail(*args):
        raise OSError("full")

    monkeypatch.setattr(*{"lock": (machine, "file_lock"), "publish": (kinds_file.os, "replace")}[failure], fail)
    assert "full" in kinds.add("camera", Use(**CAMERA), trial="next")
    assert kinds.use("camera").trials == 2 and kinds_file.Kinds(tmp_path).use("camera").trials == 1
    assert {p.name for p in tmp_path.iterdir()} == {kinds_file.FILE, "measured.lock"}


# ----------------------------------------------------------------------------------- measuring, placing, cleaning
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


def labelled(docker: Docker, keeper: str, trial: str, named: str | None = None) -> None:
    """A trial's things as its owner makes them: a world, a robot and a box, a volume and a network, their names
    ending in `named` (the trial's, by default)."""
    end = named or trial
    for part, name in (("world", f"rtb-world-{end}"), ("robot", f"rtb-robot-{end}"), ("box", f"rtb-box-{end}")):
        docker.add("container", name, robotaskbench_keeper=keeper, robotaskbench_trial=trial, robotaskbench_part=part)
    docker.add("volume", f"rtb-rt-{end}", robotaskbench_keeper=keeper, robotaskbench_trial=trial)
    docker.add("network", f"rtb-net-{end}", robotaskbench_keeper=keeper, robotaskbench_trial=trial)


class Counting(Docker):
    """Counts each container's own writes: `sizes`, but for those it can't count in the time it is given
    (`uncountable`)."""

    def __init__(self):
        super().__init__()
        self.sizes: dict[str, int] = {}
        self.uncountable: set[str] = set()
        self.counted: list[str] = []  # each count asked, in order

    def wrote(self, container: str, timeout_s: float) -> int | None:
        self.counted.append(container)
        if container in self.uncountable:
            raise TimeoutError(f"no count of {container} in {timeout_s:g} s")
        return self.sizes.get(container)


def test_a_file_removed_while_docker_counts_a_boxes_disk_is_counted_again_not_an_error(monkeypatch):
    """Docker answers 500 when a file goes under its walk, as when a solver tidies up. One that never stops can't be
    held to its cap; any other answer is the machine's own trouble."""
    from rtb.keeper.engine import Engine, EngineError

    answers: list = [500, 500, {"SizeRw": 7}]

    def call(self, method, path, **query):
        said = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(said, int):
            raise EngineError(said, "snapshotter.Usage failed: lstat /var/x: no such file or directory" if said == 500
                              else "not the walk's", f"{method} {path}")
        return said

    monkeypatch.setattr(Engine, "call", call)
    assert Engine().wrote("rtb-box-mine", 5.0) == 7
    answers[:] = [404]
    assert Engine().wrote("rtb-box-mine", 5.0) is None
    answers[:] = [500]
    with pytest.raises(TimeoutError):
        Engine().wrote("rtb-box-mine", 0.2)
    answers[:] = [501]
    with pytest.raises(EngineError):
        Engine().wrote("rtb-box-mine", 5.0)


def test_a_look_at_a_trials_disk_counts_its_own_containers_and_tells_a_file_bomb_from_a_slow_engine(monkeypatch):
    """A box with more files than can be counted in time is told, for its owner to hold to its cap, if the trial's
    world can be counted; if not, the engine is why. A box far under its cap is not walked at all, unless its files are
    many."""
    from rtb.keeper import disk
    from rtb.keeper.engine import EngineError

    monkeypatch.setattr(disk, "free_bytes", lambda: 77 * 2**30)
    docker = Counting()
    labelled(docker, "rtb-keeper-a", "mine")
    labelled(docker, "rtb-keeper-a", "other", named="theirs")
    docker.sizes = {"rtb-robot-mine": 5, "rtb-box-mine": 7 * 2**30, "rtb-box-theirs": 9}
    caps = {"rtb-robot-mine": 4 * 2**30, "rtb-box-mine": 10 * 2**30}

    def look(exact: bool = False, **more: int) -> dict:
        docker.counted = []
        return disk.look(docker, "rtb-keeper-a", "mine", {**caps, **more}, exact)

    assert look(**{"rtb-box-theirs": 1, "rtb-gone": 1}) == {
        "sizes": {"rtb-robot-mine": 5, "rtb-box-mine": 7 * 2**30}, "uncounted": [], "free": 77 * 2**30}
    docker.uncountable = {"rtb-box-mine"}
    seen = look()
    assert seen["uncounted"] == ["rtb-box-mine"] and seen["sizes"] == {"rtb-robot-mine": 5}
    docker.uncountable.add("rtb-world-mine")
    with pytest.raises(EngineError, match="the world's among them"):
        look()

    docker.uncountable = set()
    for why, box, walked in (("far under its cap", (50 * 2**20, 4 * 2**20), []),
                             ("near its cap", (6 * 2**30, 4 * 2**20), ["rtb-box-mine"]),
                             ("many files", (4096, 200 * 2**20), ["rtb-box-mine"])):
        monkeypatch.setattr(disk, "cgroup_write_bound", {"rtb-robot-mine": (1024, 1024), "rtb-box-mine": box}.get)
        look()
        assert docker.counted == walked, why
    look(exact=True)
    assert docker.counted == ["rtb-robot-mine", "rtb-box-mine"]


def test_a_keeper_removes_a_trials_things_by_its_own_label_and_nothing_else(monkeypatch):
    """Not another keeper's of the same trial id, nor what only has a name like a trial's. What Docker refuses is tried
    again."""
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


@pytest.mark.stack  # Docker itself, and no robot's stack
def test_with_docker_itself_a_keeper_sees_removes_and_places_only_what_carries_its_own_label():
    """The same with no stand-in, so that a machine shared with other work is safe."""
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
    """The machine as the keeper's measuring reads it: each container's CPU time and memory, and the machine's own."""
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
    """What other programs use is the busy CPUs less the trials' own. A trial boots on the rest of the machine, and its
    world moves to the worlds' cores once it is up. A container that names a file is sampled into it."""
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
        assert trial.taken_gb == pytest.approx(3.0) and trial.used == NOTHING, "a boot's use is not its kind's"
        assert measure.others == pytest.approx(2.0, abs=0.01), "3 CPUs busy, 1 of them the trial's"
        assert made.keeper.machine.others_cpus == pytest.approx(2.0, abs=0.01) and made.keeper.machine.free_gb == 100.0
        sets = made.keeper.layout()
        assert sorted(docker.placed) == [("rtb-box-t", placing.text(sets.rest)), ("rtb-robot-t", placing.text(sets.rest)),
                                         ("rtb-world-t", placing.text(sets.rest))], "booting: all of it on the rest"
        docker.placed.clear()
        assert said(line, {"say": "boot"}) == {"boot": True} and said(line, {"say": "up"}) == {"up": True}
        measure.place()  # as the keeper's door has it done the moment a trial comes up
        assert docker.placed == [("rtb-world-t", placing.text(sets.worlds))], "up: its world on the worlds' cores"
        until(lambda: sampled)
        assert sampled == [("rtb-robot-t", str(tmp_path / "trials" / "t" / "robot_cpu.jsonl"))]
    finally:
        made.server.close()


# ----------------------------------------------------------------------------------------------------- cameras on a GPU
def test_camera_cost_is_learned_without_scoring_or_cpu_samples_and_told_twice_counts_once(machine):
    """A late camera lowers the machine's target, and a stream that broke doesn't. A clean trial proves its kind."""
    def sample(ident, what):
        line = up(machine.trial(ident))
        assert "ended" in said(line, {"say": "ended", "what": what, "draw_s": .12})
        over(line, what, draw_s=.12)  # said again, as after an answer that was lost

    def fits(kind="camera", device="gpu:0"):
        return machine.ask({"op": "holds", "kind": kind, "use": CAMERA, "devices": [device]})["holds"]

    sample("disconnected", "camera_failed")
    assert fits()["count"] == 5  # 5 * .12 s/s, even with no cgroup sample
    loaded = kinds_file.Kinds(machine.folder)
    assert loaded.priced(room.Ask("camera", Use(**CAMERA), device="gpu:0")).use.draw_s == .12
    assert fits()["trials"] == 0
    assert machine.keeper.target.share == target.START
    sample("late", "camera_late")
    assert fits()["count"] == 5 and machine.keeper.target.share == target.START * target.BACK_OFF
    sample("good", "counted")
    assert fits()["count"] > 5 and machine.keeper.target.share == target.START * target.BACK_OFF
    assert machine.kinds.use("camera") is None


def test_clean_gpu_measurements_allow_overlap_without_bypassing_backoff(machine):
    """Cameras measured on a GPU have a process each, so their costs aren't added up, until one is late."""
    kinds = machine.kinds
    ask = room.Ask("rgbd", Use(**CAMERA, draw_s=.34), device="gpu:0")

    def capacity():
        return room.holds(kinds.priced(ask), [], machine.keeper.machine)

    assert capacity() == 1
    for device in ("gpu:0", "cpu"):
        kinds.add("rgbd", None, device=device, draw_s=.3431, what=target.What.COUNTED)
    proven = capacity()
    assert proven > 2, "its own process each: what they take together is `frame_wait`'s"
    cpu = kinds.priced(room.Ask("rgbd", ask.use, device="cpu"))
    assert room.holds(cpu, [], machine.keeper.machine) == 1
    measured = kinds.priced(ask)
    unknown = room.Ask("other", ask.use, device="gpu:0")  # the cameras of no known cost have a budget of their own
    assert room.drawing(unknown, [measured, unknown]) is None and room.drawing(unknown, [measured, unknown, unknown])
    kinds.add("rgbd", None, device=ask.device, draw_s=.3431, what=target.What.CAMERA_LATE)
    assert capacity() == 1


def test_live_frames_defer_both_a_new_camera_and_an_already_reserved_boot(machine):
    """A device whose frames already take two thirds of each second takes no more, whatever the new one was measured to
    cost."""
    from rtb.render.__main__ import report_frames

    use = {**CAMERA, "draw_s": .12}
    a, b = up(machine.trial("running", use=use)), machine.trial("reserved", use=use)
    assert "room" in said(b)
    forecast = dict(op="holds", most=1, devices=["gpu:0"], kind="next", use=use)
    assert machine.ask(forecast)["holds"]["count"] == 1

    def report(share):
        report_frames(machine.folder / wire.SOCKET, "gpu:0", share)
        with machine.keeper.changed:
            assert machine.keeper.changed.wait_for(
                lambda: machine.keeper.status()["frame_share"] == {"gpu:0": share}, timeout=3)

    report(.68)
    assert machine.ask(forecast)["holds"]["count"] == 0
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


def test_a_late_camera_lowers_what_the_machine_takes_for_a_while_and_bars_no_kind_for_good(machine):
    """It counts as never measured until its next clean trial, and leaves no limit behind."""
    use = {**CAMERA, "draw_s": .1}
    lines = [up(machine.trial(str(n), use=use)) for n in range(2)]
    over(lines[0], "counted", draw_s=.1)
    before = machine.ask({"op": "status"})["target"]
    over(lines[1], "camera_late", draw_s=.1)
    assert machine.ask({"op": "status"})["target"] == pytest.approx(before * target.BACK_OFF)

    def most() -> int:
        kinds = kinds_file.Kinds(machine.folder)
        return room.holds(kinds.priced(room.Ask("camera", Use(**use, trials=1), device="gpu:0")), [], machine.keeper.machine)

    wary = most()
    machine.kinds.add("camera", None, device="gpu:0", draw_s=.1, what=target.What.COUNTED)
    assert 1 < wary < most()


def test_cameras_measured_on_a_gpu_start_as_many_at_once_as_the_cpus_boot_and_one_never_measured_alone(tmp_path):
    kinds = kinds_file.Kinds(tmp_path)
    for idx in range(20):
        kinds.add(f"world-{idx}", Use(0.15, 0.05, 0.8), device="gpu:0", draw_s=0.05, what=target.What.COUNTED)
    keeper = Keeper(kinds)
    keeper.look(Machine(CORES, others_cpus=0.0, memory_gb=120.0, free_gb=100.0, disk_free_gb=500.0, target=0.75))
    known = [kinds.priced(room.Ask(f"world-{idx}", kinds.use(f"world-{idx}"), device="gpu:0")) for idx in range(20)]
    unknown = kinds.priced(room.Ask("new", Use(0.15, 0.05, 0.8, draw_s=0.04), device="gpu:0"))
    assert room.drawing(known[-1], known) is None, "20 fit, though they draw a whole second of each between them"
    busy = [room.Held(known[0], frame_share=0.65)]
    assert room.frame_wait(known[0], busy) is None and room.frame_wait(unknown, busy) is not None

    def boots(ident: str) -> bool:
        looks = iter([False])
        return keeper.boot(ident, stop=lambda: next(looks, True))

    at_once = int(8 // BOOT_CPUS)  # the slow cores that take no interrupt
    trials = [f"t{i}" for i in range(at_once + 1)]
    for ident in trials:
        assert keeper.admit(ident, known[0])
    assert [boots(ident) for ident in trials] == [True] * at_once + [False]
    for ident in trials:
        keeper.gone(ident)
    assert keeper.admit("new", unknown) and keeper.admit("known", known[0])
    assert boots("new") and not boots("known")
