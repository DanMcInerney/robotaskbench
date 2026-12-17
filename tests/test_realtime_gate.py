"""The real-time host's gate (rtb/hosts/realtime/gate.py), between what the world reports (world.py's `Host.report`), a robot's
`Limits` and the classifier (rtb/trial/classify.py): each failure by name, void where the machine or RTB failed and scored where
a solver with a login could have done it.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pytest

from rtb.core.usage import Usage
from rtb.hosts.realtime import I2c, Limits, Realtime, Serial, Unit, gate
from rtb.kits import KITS
from rtb.kits.wire import realtime
from rtb.trial.classify import classify

REALTIME_KITS = [kit for kit in KITS if realtime(kit) is not None]  # every robot on the real-time host
LOOP, TTY = "/dev/i2c-1", "/dev/ttyS2"
ROBOT = Realtime("pupper", cpus=1, memory="1g", nodes=(I2c(LOOP, "i2c", bus_hz=100_000, nack_errno=121), Serial(TTY, "dialout")),
                 units=(Unit("loop", ("loop",), "pi"), Unit("spawner", ("spawner",), "pi", ends=True)), login="/run/rtb-login",
                 limits=Limits(lag_ms=75.0, loop=LOOP, loop_hz=45, wait_ms=25.0, late_run=4))
READY_NS = 10_400_000_000  # the ready line at 10.4 s: second 10 is boot's, and 11 on are judged
T0_WALL_S = 1_762_300_000.0  # power-on on the wall clock


def row(t, lag=2.0, stall=1.0, step=0.01, loop=50, late=0, work=0.5, answer=1.0, refused=0, unread=5.0, failed=0):
    """A second's row (world.py's `Host.report`): `step` is the wall clock's step, `work` the world's between two steps,
    `answer` how long a tty's answer took at the most, ms, `refused` a tty's frames refused and bytes dropped, `unread` the
    longest the devices process went between two looks at its fds, ms, and `failed` the times a tty's model failed."""
    return [t, lag, work, [], 60, stall, step, [loop, 50], late, answer, refused, unread, failed]


def report(*changed, exits=None, seconds=20, boot=10):
    rows = {t: row(t) for t in range(0, seconds)}
    rows[boot] = row(boot, lag=900.0, loop=3)  # boot's: never judged
    for r in changed:
        rows[r[0]] = r
    exits = exits or {"spawner": (0, 9.0)}
    return {"seconds": [rows[t] for t in sorted(rows)], "exits": {k: c for k, (c, _) in exits.items()},
            "exit_s": {k: s for k, (_, s) in exits.items()}, "t0_wall_ns": round(T0_WALL_S * 1e9)}


def windows(waits=None, missing=()):
    """A Windows host's samples of its wait for the VM's CPUs, one at the end of each second it covers, by the gate's
    measure (`HOST_WAIT_OF`) and the other at nothing."""
    other = ({"total", "max"} - {gate.HOST_WAIT_OF}).pop()
    return [{"t": T0_WALL_S + t + 1.0, gate.HOST_WAIT_OF: (waits or {}).get(t, 2000.0), other: 0.0}
            for t in range(20) if t not in missing]


def robot_cpu(waits=None, used=0.2, upto=21, throttled=()):
    """The host's samples of the robot's cgroup (rtb/hosts/realtime/cgsample.py), cumulative, one in the middle of each
    second until `upto`: the interval after second `t`'s sample waited `waits[t]` ms (2 by default) and used `used` CPUs,
    so it overlaps seconds `t` and `t + 1`, and those in `throttled` were held to their quota. `used` may be a function of
    `t`."""
    samples, some, usage, held = [], 0, 0, 0
    for t in range(upto):
        samples.append({"t": T0_WALL_S + t + 0.5, "some_us": some, "usage_us": usage, "nr_throttled": held,
                        "throttled_us": 0})
        some += round((waits or {}).get(t, 2.0) * 1000)
        usage += round((used(t) if callable(used) else used) * 1e6)
        held += t in throttled
    return samples


def test_a_healthy_run_counts_and_boots_second_is_not_judged() -> None:
    verdict = gate.judge(report(), ROBOT, READY_NS)
    assert verdict["void"] is None and verdict["scored"] == []
    assert verdict["judged_s"] == pytest.approx(9.6)  # 11 through 19, to the ready line's 10.4
    assert verdict["worst"] == {"lag_ms": 2.0, "stall_ms": 1.0, "clock_step_ms": 0.01, "loop_hz": 50, "late_run": 0,
                                "host_wait_ns": None, "robot_wait_ms": None, "answer_ms": 1.0, "unread_ms": 5.0,
                                "canary_ms": None, "camera_ms": None}
    assert "canary" not in verdict and "killed" not in verdict  # a stack with no canary, and no kill


@pytest.mark.parametrize("changed, name", [(row(12, lag=80.0), "world_late"), (row(13, step=-400.0), "clock_stepped")])
def test_a_late_world_or_a_stepped_clock_is_void(changed, name) -> None:
    verdict = gate.judge(report(changed), ROBOT, READY_NS)
    assert verdict["void"]["failure"] == name and verdict["void"]["t_s"] == pytest.approx(changed[0] - 10.4)


def test_a_devices_process_that_went_past_lag_ms_between_two_looks_at_its_fds_voids_the_run_in_the_episode_and_the_gap() -> None:
    """The devices process's own lateness (world.py's `unread_ms`): the longest a ready fd could have sat unread, which no
    answer's time shows on an exchange node (the Pupper's hub, the Microduck's ToF). Past `lag_ms` it is the world's, void,
    named before a symptom of the same second; at it, nothing."""
    at = gate.judge(report(row(12, unread=75.0)), ROBOT, READY_NS)
    assert at["void"] is None and at["worst"]["unread_ms"] == 75.0, at
    over = gate.judge(report(row(12, unread=75.5, loop=30)), ROBOT, READY_NS)  # and the loop slow in the same second
    assert over["void"]["failure"] == "devices_late" and over["void"]["t_s"] == pytest.approx(1.6), over
    assert "75.5 ms between two looks" in over["void"]["why"], over
    old = report(row(12, unread=75.5))
    old["seconds"] = [r[:11] for r in old["seconds"]]  # a report from before the column: nothing to judge
    assert gate.judge(old, ROBOT, READY_NS)["void"] is None
    for unread, voids in ((75.0, False), (76.0, True)):
        verdict = gate.judge({**report(), "gap": {**GAP, "unread_ms": unread}}, ROBOT, READY_NS)
        assert (verdict["void"] or {}).get("failure") == ("devices_late" if voids else None), verdict
        if voids:
            assert verdict["void"]["t_s"] == 0.0 and gate.GAP in verdict["void"]["why"], verdict


def test_a_devices_process_that_failed_voids_the_run_and_is_named_first_of_whatever_else_it_shows() -> None:
    """The devices process's end or silence (`HostClient`) is RTB's own failure: the first void, though a `world_late` second
    comes before it, and the verdict without the key is what it was."""
    late = report(row(12, lag=80.0))
    assert gate.judge(late, ROBOT, READY_NS)["void"]["failure"] == "world_late"
    failed = gate.judge({**late, "devices_failed": {"t_s": 14.2, "why": "the devices process ended (exit -9)"}},
                        ROBOT, READY_NS)
    assert failed["void"]["failure"] == "devices_failed" and failed["scored"] == [], failed
    assert failed["void"]["t_s"] == pytest.approx(3.6) and "exit -9" in failed["void"]["why"]  # second 14, from 10.4 s
    assert gate.judge({**report(), "devices_failed": None}, ROBOT, READY_NS)["void"] is None


@pytest.mark.parametrize("changed, exits, name", [
    ([row(14, loop=30)], None, "loop_slow"),
    ([row(14, late=4)], None, "answer_missed"),
    ([], {"spawner": (0, 9.0), "loop": (-9, 14.2)}, "died"),
    ([], {"spawner": (1, 14.5)}, "died"),  # one that should end, failing after the ready line
])
def test_a_robots_symptom_is_the_solvers_on_a_healthy_host_with_a_login(changed, exits, name) -> None:
    scored = gate.judge(report(*changed, exits=exits), ROBOT, READY_NS)
    assert scored["void"] is None and [s["failure"] for s in scored["scored"]] == [name]

    no_login = gate.judge(report(*changed, exits=exits), replace(ROBOT, login=None), READY_NS)
    assert no_login["void"]["failure"] == name and "no solver can log in" in no_login["void"]["why"]

    starved = report(*changed, row(13, stall=gate.STARVED_MS), exits=exits)  # the second before the symptom's
    verdict = gate.judge(starved, ROBOT, READY_NS)
    assert verdict["void"]["failure"] == name and "starved" in verdict["void"]["why"] and verdict["scored"] == []


def test_a_death_a_solver_reaches_without_a_login_is_scored_on_a_healthy_host_and_void_starved() -> None:
    """A robot with no login whose program a solver reaches all the same, over its network: that program's death counts against the solver."""
    robot = replace(ROBOT, login=None, scored_deaths=("loop",))
    exits = {"spawner": (0, 9.0), "loop": (-6, 14.2)}
    healthy = gate.judge(report(exits=exits), robot, READY_NS)
    assert healthy["void"] is None and [(s["failure"], s["why"]) for s in healthy["scored"]] == [("died", "loop exited -6")]
    starved = gate.judge(report(row(13, stall=gate.STARVED_MS), exits=exits), robot, READY_NS)
    assert starved["void"]["failure"] == "died" and "starved" in starved["void"]["why"] and starved["scored"] == []
    for changed, exits, failure in ((row(14, loop=30), None, "loop_slow"), (None, {"spawner": (1, 14.5)}, "died")):
        other = gate.judge(report(*filter(None, [changed]), exits=exits), robot, READY_NS)  # not a named death: void
        assert other["void"]["failure"] == failure and "no solver can log in" in other["void"]["why"], other


@pytest.mark.parametrize("exits, names", [
    (None, ["loop_slow"]),  # a NaN at the Pupper's controller: the maker's stack deactivates its own hardware (P's finding)
    ({"spawner": (0, 9.0), "loop": (-9, 14.2)}, ["died", "loop_slow"]),  # a `sudo` login kills the controller
])
def test_a_loop_the_solver_stopped_is_scored_to_the_end_and_never_void(exits, names) -> None:
    worst_solver = 39.0  # the world's worst wait in a second with a login's 16 spinners in each robot
    stopped = [row(t, loop=0, stall=worst_solver) for t in range(14, 20)]  # nothing on the loop's node from 14 s to the end
    verdict = gate.judge(report(*stopped, exits=exits), ROBOT, READY_NS)
    assert verdict["void"] is None and sorted(s["failure"] for s in verdict["scored"]) == names, verdict
    loop_slow = next(s for s in verdict["scored"] if s["failure"] == "loop_slow")
    assert loop_slow["t_s"] == pytest.approx(3.6) and loop_slow["seconds"] == 5  # 14 to 18: the last may not have ended


@pytest.mark.parametrize("samples, failure, why", [
    (windows(), None, None),  # Windows' wait healthy: the solver's
    (windows({12: gate.HOST_WAIT_NS}), None, None),  # starved two seconds before: the solver's still
    (windows({13: gate.HOST_WAIT_NS}), "loop_slow", "Windows kept the VM's CPUs waiting"),  # the second before the symptom's
    (windows(missing=(13, 14)), "host_unseen", "wasn't sampled"),  # no sample then: a broken sampler, by name
])
def test_on_a_windows_host_its_wait_for_the_vms_cpus_can_starve_a_second_the_world_never_saw(samples, failure, why) -> None:
    verdict = gate.judge(report(row(14, loop=30)), ROBOT, READY_NS, samples)  # the world's own wait flat throughout (P's)
    if failure is None:
        assert verdict["void"] is None and [s["failure"] for s in verdict["scored"]] == ["loop_slow"], verdict
        assert verdict["worst"]["host_wait_ns"] == max(s[gate.HOST_WAIT_OF] for s in samples), verdict["worst"]
    else:
        assert verdict["void"]["failure"] == failure and why in verdict["void"]["why"], verdict
        assert verdict["scored"] == [], verdict


@pytest.mark.parametrize("starved_at, void", [(15, None), (9, "loop_slow")])
def test_a_symptom_is_judged_at_its_onset_and_a_starved_second_inside_it_is_left_out_not_void(starved_at, void) -> None:
    """A login's robot with its loop slow from 10 s to 20 s: one starved second inside it (15, and so 16, the second after)
    leaves the symptom scored from its onset, those seconds left out of its count; one at its onset (the second before)
    voids it, since the machine may have started it (F7)."""
    slow = [row(t, loop=30, stall=gate.STARVED_MS if t == starved_at else 1.0) for t in range(10, 21)]
    starved = [row(starved_at, stall=gate.STARVED_MS)] if starved_at < 10 else []
    verdict = gate.judge(report(*slow, *starved, seconds=22, boot=0), ROBOT, 0)
    if void is None:
        assert verdict["void"] is None, verdict
        assert [(s["failure"], s["t_s"], s["seconds"]) for s in verdict["scored"]] == [("loop_slow", 10.0, 9)], verdict
    else:
        assert verdict["void"]["failure"] == void and "starved" in verdict["void"]["why"], verdict
        assert verdict["scored"] == [], verdict


def test_a_symptom_after_a_scored_death_goes_with_it_and_one_before_it_stays_void() -> None:
    """A robot with no login whose program a solver reaches (`scored_deaths`), dead at 14.2 s, its loop's node silent from
    the next second (F8; the TurtleBot3's `loop_hz`, once set): the death is scored, and the slow loop after it is the
    death's (`then`), never void. A slow loop that began before the death is no death's where the robot names no unit as
    the loop's (`Limits.loop_unit`): void, by name, as before."""
    robot = replace(ROBOT, login=None, scored_deaths=("loop",))
    exits = {"spawner": (0, 9.0), "loop": (-6, 14.2)}
    after = gate.judge(report(*(row(t, loop=0) for t in range(15, 21)), exits=exits, seconds=22), robot, READY_NS)
    assert after["void"] is None, after
    (died,) = after["scored"]
    assert (died["failure"], died["why"], died["seconds"]) == ("died", "loop exited -6", 1), died
    assert [(s["failure"], s["t_s"], s["seconds"]) for s in died["then"]] == [("loop_slow", pytest.approx(4.6), 6)], died
    same_second = gate.judge(report(*(row(t, loop=0) for t in range(14, 21)), exits=exits, seconds=22), robot, READY_NS)
    assert same_second["void"] is None and same_second["scored"][0]["then"][0]["t_s"] == pytest.approx(3.6), same_second
    before = gate.judge(report(*(row(t, loop=0) for t in range(13, 21)), exits=exits, seconds=22), robot, READY_NS)
    assert before["void"]["failure"] == "loop_slow" and "no solver can log in" in before["void"]["why"], before
    starved = gate.judge(report(row(13, stall=gate.STARVED_MS), *(row(t, loop=0) for t in range(15, 21)), exits=exits,
                                seconds=22), robot, READY_NS)
    assert starved["void"]["failure"] == "died" and "starved" in starved["void"]["why"], starved  # no death scored


LEADS = replace(ROBOT, login=None, scored_deaths=("loop", "spawner"), limits=replace(ROBOT.limits, loop_unit="loop"))
SLOW = (row(13, loop=6), *(row(t, loop=0) for t in range(14, 21)))  # the unplugged servo's: 6 arrivals, then none


def leads(*changed, dies=("loop", -6, 15.4)) -> dict:
    """LEADS' verdict with its loop slow from 13 s to the end (SLOW) and a death, by default the loop's own program's at
    15.4 s, its exit once the kernel has its core (turtlebot3_node's comes about 1.7 s after its last write)."""
    exits = {"spawner": (0, 9.0)}
    if dies:
        exits[dies[0]] = dies[1:]
    rows = {r[0]: r for r in (*SLOW, *changed)}
    return gate.judge(report(*rows.values(), exits=exits, seconds=22), LEADS, READY_NS)


def test_a_slow_loop_into_the_death_of_the_program_that_makes_it_goes_with_the_death_on_a_healthy_host() -> None:
    """The joined gate (6 November): with the Burger's `loop_hz` at 21, turtlebot3_node's loop fell a second or so before
    each fault killed it (a dropped status, an unplugged servo, the pack under 11 V), and that `loop_slow`, void on a robot
    with no login, came ahead of the scored death. A slow loop whose onset is in the DEATH_LOOKBACK_S before the death of
    the unit that makes the loop's arrivals (`Limits.loop_unit`) goes with that death (its `before`), when the gate
    scores the death: the host seen healthy at both onsets and the world unhurt in the window. Otherwise it's void, as
    before: the world hurt there (and the death void with it), the host starved at the loop's onset, the death another
    program's, past the lookback, or none."""
    healthy = leads()
    assert healthy["void"] is None, healthy
    (died,) = healthy["scored"]
    assert (died["failure"], died["t_s"], died["why"]) == ("died", pytest.approx(4.6), "loop exited -6"), died
    assert [(s["failure"], s["t_s"], s["seconds"]) for s in died["before"]] == [("loop_slow", pytest.approx(2.6), 8)]
    edge = leads(row(12, loop=20))  # its onset DEATH_LOOKBACK_S before the death's second: the lookback's first
    assert edge["void"] is None and edge["scored"][0]["before"][0]["t_s"] == pytest.approx(1.6), edge

    for changed, dies, failure, why in (
        ([row(14, loop=0, late=1, answer=26.0)], ("loop", -6, 15.4), "loop_slow", "no solver can log in"),  # the world hurt
        ([row(12, stall=gate.STARVED_MS)], ("loop", -6, 15.4), "loop_slow", "starved"),  # starved at its onset
        ([], ("spawner", 1, 15.4), "loop_slow", "no solver can log in"),  # another program's death, scored alone
        ([], ("loop", -6, 17.4), "loop_slow", "no solver can log in"),  # past the lookback: 13 s is 4 before 17
        ([], None, "loop_slow", "no solver can log in"),  # no death follows
    ):
        verdict = leads(*changed, dies=dies)
        assert verdict["void"]["failure"] == failure and verdict["void"]["t_s"] == pytest.approx(2.6), (dies, verdict)
        assert why in verdict["void"]["why"], (dies, verdict)
        assert not any("before" in s for s in verdict["scored"]), (dies, verdict)
    hurt = leads(row(14, loop=0, late=1, answer=26.0))
    assert hurt["scored"] == [], hurt  # the death itself void: the world's answer past the 25 ms the robot waits, before it
    other = leads(dies=("spawner", 1, 15.4))
    assert [(s["failure"], s["why"]) for s in other["scored"]] == [("died", "spawner exited 1")], other

    with pytest.raises(ValueError, match="none of the robot's units"):
        gate.judge(report(), replace(LEADS, limits=replace(LEADS.limits, loop_unit="relay")), READY_NS)


@pytest.mark.parametrize("answer_ms, voids", [(31.0, False), (33.0, True)])  # either side of the Burger's 32.1 ms
def test_the_gate_voids_the_burger_for_a_row_with_an_answer_in_a_row_late_and_not_for_one_without(answer_ms, voids) -> None:
    """turtlebot3_node waits 34.11 ms for the shortest status, which is `wait_ms` 32.1 and 2 ms (turtlebot3.realtime's text).
    The gate reads the world's count (`late_run`) and judges nothing itself, so each row here says what the host counted
    for an answer of that time, which tests/test_realtime_container.py's host test checks either side of the limit; no
    solver can log in to the Burger, so the world's lateness is void by name."""
    from rtb.robots.turtlebot3 import realtime as tr

    robot = tr.realtime()
    verdict = gate.judge(report(row(14, late=int(voids), answer=answer_ms)), robot, READY_NS)
    assert verdict["scored"] == [] and verdict["worst"]["answer_ms"] == answer_ms, verdict
    if voids:
        assert verdict["void"]["failure"] == "answer_missed", verdict
        assert "took more than 32.1 ms to go out" in verdict["void"]["why"], verdict
    else:
        assert verdict["void"] is None, verdict


def test_the_burgers_loop_is_turtlebot3_nodes_whose_death_a_solver_reaches() -> None:
    from rtb.robots.turtlebot3 import realtime as tr

    robot = tr.realtime()
    assert robot.limits.loop_unit == "turtlebot3_node" and robot.limits.loop == tr.OPENCR_PORT
    assert robot.limits.loop_unit in robot.scored_deaths and robot.limits.loop_unit in {u.name for u in robot.units}
    unit = next(u for u in robot.units if u.name == robot.limits.loop_unit)
    assert unit.argv[unit.argv.index("-i") + 1] == robot.limits.loop  # its USB port is the loop's node


@pytest.mark.parametrize("dies", [None, ("loop", -6, 15.4)])
def test_of_a_seconds_voids_the_worlds_own_is_named_first(dies) -> None:
    """tests/test_turtlebot3.py's `late36`: the world held an answer 36 ms, past `wait_ms`, and turtlebot3_node's loop fell
    in the same second, then the node died. The void names the world's late answer (`answer_missed`), not the slow loop
    it caused; and the world's lag before either."""
    held = leads(row(13, loop=13, late=4, answer=36.3), dies=dies)
    assert held["void"]["failure"] == "answer_missed" and held["void"]["t_s"] == pytest.approx(2.6), held
    assert held["scored"] == [], held  # a death after it is void: the world hurt
    late = leads(row(13, loop=13, late=4, answer=36.3, lag=80.0), dies=dies)
    assert late["void"]["failure"] == "world_late", late


@pytest.mark.parametrize("stalls, failure", [
    ({13: None, 14: None}, "host_unseen"),  # no PSI where the world ran: never healthy (F11)
    ({14: None}, "host_unseen"),  # the onset's own second unread
    ({}, None),
])
def test_a_symptom_where_the_worlds_own_wait_was_never_read_is_unseen_not_healthy(stalls, failure) -> None:
    changed = [row(t, stall=stall, loop=30 if t == 14 else 50) for t, stall in stalls.items()]
    verdict = gate.judge(report(row(14, loop=30), *changed), ROBOT, READY_NS)
    if failure is None:
        assert verdict["void"] is None and [s["failure"] for s in verdict["scored"]] == ["loop_slow"], verdict
    else:
        assert verdict["void"]["failure"] == failure and "PSI" in verdict["void"]["why"], verdict


def test_windows_samples_are_placed_by_the_vms_clock_whatever_windows_clock_says() -> None:
    """Windows' samples are stamped by Windows' clock, the world's seconds by the VM's: with Windows' clock 1.5 s behind
    (the offset the stack measures as it starts, the VM's less Windows'), every sample still lands in its second, and with
    no measure none can be placed (F13)."""
    offset = 1.5
    true = windows({13: gate.HOST_WAIT_NS})
    stamped = [{**s, "t": s["t"] - offset} for s in true]  # what Windows' clock said
    t0 = round(T0_WALL_S * 1e9)
    assert gate._by_second(stamped, t0, offset) == gate._by_second(true, t0) and len(gate._by_second(true, t0)) == 20
    placed = gate.judge(report(row(14, loop=30)), ROBOT, READY_NS, stamped, host_clock_s=offset)
    assert placed["void"]["failure"] == "loop_slow" and "Windows kept" in placed["void"]["why"], placed
    assert placed["host_clock_s"] == offset
    unplaced = gate.judge(report(row(14, loop=30)), ROBOT, READY_NS, stamped, host_clock_s=None)
    assert unplaced["void"]["failure"] == "host_unseen" and "wasn't measured" in unplaced["void"]["why"], unplaced


@pytest.mark.parametrize("samples, failure, why", [
    (robot_cpu(), None, None),  # the robot's own wait flat: the death is the solver's
    (robot_cpu({11: 40.0}), None, None),  # it waited, but from 11.5 s to 12.5 s, before the second before the death's
    (robot_cpu({12: 40.0}), "died", "the robot waited 40 ms"),  # to 13.5 s, in the second before: the machine's
    (robot_cpu({12: 40.0}, used=0.95), None, None),  # at its cap: its own load's wait, the solver's
    (robot_cpu({13: 33.8}), None, None),  # T's cgdiag: the crash's own capture, in the death's own second, is no cause
    (robot_cpu(upto=12), "host_unseen", "robot's own wait"),  # the sampler stopped
    ([{"t": T0_WALL_S + 1.0, "missing": "no cgroup for 0123456789ab"}], "host_unseen", "robot's own wait"),
])
def test_a_death_where_the_robots_own_container_waited_under_its_cap_is_the_machines(samples, failure, why) -> None:
    """The robot's cgroup, sampled by the host each second (F3): on a robot with no login, a death where, in the second
    before its own, the robot waited ROBOT_WAIT_MS or more for a CPU while it used under its cap is void as starved. Its
    own second isn't judged: the crash's capture waits there (T's cgdiag, 33.8 ms where turtlebot3_node died)."""
    robot = replace(ROBOT, login=None, scored_deaths=("loop",))
    exits = {"spawner": (0, 9.0), "loop": (-6, 14.2)}
    verdict = gate.judge(report(exits=exits), robot, READY_NS, robot_cpu=samples)
    if failure is None:
        assert verdict["void"] is None and [s["failure"] for s in verdict["scored"]] == ["died"], verdict
    else:
        assert verdict["void"]["failure"] == failure and why in verdict["void"]["why"], verdict
    login = gate.judge(report(exits=exits), ROBOT, READY_NS, robot_cpu=samples)  # a login's processes share its cgroup
    assert login["void"] is None and login["worst"]["robot_wait_ms"] is None, login


@pytest.mark.parametrize("samples, void", [
    (robot_cpu(used=0.95), None),  # its own computer full: only a solver's traffic does that here
    (robot_cpu({12: 40.0}, used=0.95), None),  # its wait at its cap is its own load's, not the machine's
    (robot_cpu({12: 900.0}, used=0.6, throttled=[12]), None),  # a flood's ramp: held to its quota in part of the interval
    (robot_cpu({12: 40.0}, used=gate.ROBOT_THROTTLED_SHARE, throttled=[12]), None),  # a flood in pulses: real use behind it
    (robot_cpu({12: 40.0}, used=0.2, throttled=[12]), "the robot waited 40 ms"),  # its own programs' burst: the machine's
    (robot_cpu({12: 40.0}, used=gate.ROBOT_THROTTLED_SHARE - 0.01, throttled=[12]), "the robot waited 40 ms"),  # just under
    (robot_cpu(used=0.5), "no solver can log in"),  # under its cap: not shown to be the solver's, void by name
    (robot_cpu({12: 40.0}, used=0.5), "the robot waited 40 ms"),  # never throttled: the machine's
    (None, "no solver can log in"),  # nothing sampled it
])
def test_a_slow_loop_or_a_death_with_a_no_login_robots_own_computer_full_is_the_solvers(samples, void) -> None:
    """A void the solver's own traffic caused is scored against it (gap 12 of the real-clock report): a solver reaches a robot
    with no login over its network, and only that fills its computer (24 WebRTC sessions took the Microduck's 4 CPUs).
    Under the cap nothing says it's the solver's, and CFS throttling a burst at low use is the machine's: the quota is RTB's, a
    real robot's board has none. A late answer is the world's own failing, whoever's load is on the robot, and a late world or a
    stepped clock are always the machine's."""
    robot = replace(ROBOT, login=None)
    slow = gate.judge(report(row(14, loop=30)), robot, READY_NS, robot_cpu=samples)
    dead = gate.judge(report(exits={"spawner": (0, 9.0), "loop": (-9, 14.2)}), robot, READY_NS, robot_cpu=samples)
    for verdict, failure in ((slow, "loop_slow"), (dead, "died")):
        if void is None:
            assert verdict["void"] is None and [s["failure"] for s in verdict["scored"]] == [failure], verdict
        else:
            assert verdict["void"]["failure"] == failure and void in verdict["void"]["why"] and not verdict["scored"], verdict

    # a flood's first second is a ramp (real, 9 November: 30.7 ms of wait at 1.12 CPUs of 4, then the cap): the second after counts
    ramp = gate.judge(report(row(14, loop=30)), robot, READY_NS, robot_cpu=robot_cpu({13: 30.7}, used=lambda t: 0.95 if t >= 15 else 0.3))
    assert ramp["void"] is None and [s["failure"] for s in ramp["scored"]] == ["loop_slow"], ramp
    late = gate.judge(report(row(14, loop=30)), robot, READY_NS, robot_cpu=robot_cpu({13: 30.7}, used=lambda t: 0.95 if t >= 16 else 0.3))
    assert late["void"]["failure"] == "loop_slow" and "the robot waited 30.7 ms" in late["void"]["why"], late  # too long after

    full = robot_cpu(used=0.95)
    for world, name in ((row(14, late=4), "answer_missed"), (row(14, lag=80.0), "world_late"), (row(14, step=-400.0), "clock_stepped")):
        verdict = gate.judge(report(world), robot, READY_NS, robot_cpu=full)
        assert verdict["void"]["failure"] == name and not verdict["scored"], verdict


def test_a_death_with_33_8_ms_of_robot_wait_in_its_own_second_and_2_in_the_one_before_is_scored() -> None:
    """The one robot second over ROBOT_WAIT_MS in 4 Burger stacks was
    turtlebot3_node's death's own, 33.8 ms, its crash's capture; the second before had 2 ms. Scored, not void."""
    robot = replace(ROBOT, login=None, scored_deaths=("loop",))
    t0 = round(T0_WALL_S * 1e9)
    samples = [{"t": T0_WALL_S + t, "some_us": some, "usage_us": 200_000 * t, "nr_throttled": 0, "throttled_us": 0}
               for t, some in ((12.0, 0), (13.0, 2_000), (14.0, 4_000), (15.0, 4_000 + 33_800))]
    assert [i[2] for i in gate.robot_intervals(samples, t0)] == [2.0, 2.0, 33.8]  # 12 s; 13 s, before; the death's
    verdict = gate.judge(report(exits={"spawner": (0, 9.0), "loop": (-6, 14.2)}), robot, READY_NS, robot_cpu=samples)
    assert verdict["void"] is None and [s["failure"] for s in verdict["scored"]] == ["died"], verdict
    slow = gate.judge(report(row(14, loop=30)), robot, READY_NS, robot_cpu=samples)  # any other symptom: its onset's too
    assert slow["void"]["failure"] == "loop_slow" and "the robot waited 33.8 ms" in slow["void"]["why"], slow


GAP = {"from_s": 10.34, "to_s": 10.4, "late_run": 0}  # the boot's end to the first step, served (F27a)


@pytest.mark.parametrize("gap, failure, why", [
    (None, None, None),  # a report with no gap: as before
    ({}, None, None),  # the host served the devices through it: the death at the episode's 0 is the solver's
    ({"late_run": 4}, "answer_missed", "4 of a tty's answers in a row took more than 25 ms to go out " + gate.GAP),
])
def test_late_answers_before_the_first_step_void_a_death_at_the_episodes_0_that_would_be_scored(gap, failure, why):
    """Answers late in the ready line's second, between the boot's end and the episode's first
    step (the report's `gap`), and a death at t 0.0 that follows (turtlebot3_node, reading out of step): void, not scored.
    The gap was in the ready line's second, which the gate never judged."""
    robot = replace(ROBOT, login=None, scored_deaths=("loop",))
    r = report(exits={"spawner": (0, 9.0), "loop": (-6, 10.4)})
    r["gap"] = None if gap is None else {**GAP, **gap}
    verdict = gate.judge(r, robot, READY_NS)
    if failure is None:
        assert verdict["void"] is None and [(s["failure"], s["t_s"]) for s in verdict["scored"]] == [("died", 0.0)]
    else:  # and the death itself void, the world late before it (P4's rule)
        assert verdict["void"]["failure"] == failure and verdict["void"]["t_s"] == 0.0, verdict
        assert why in verdict["void"]["why"] and verdict["scored"] == [], verdict


@pytest.mark.parametrize("ready_row, gap, why", [
    ({}, {}, None),  # a healthy host: the death is the solver's, and the silent loop after it goes with it (F8)
    ({"late": 1, "answer": 26.0}, {}, "took 26 ms to answer a tty in the ready line's second, past the 25 ms"),  # the host counted it late
    ({"answer": 26.0}, {}, None),  # past wait_ms but not late: the board's own time (a firmware's modelled wait) is not the world's
    ({"answer": 24.0}, {}, None),  # under wait_ms: the program was still waiting
    ({"late": 1, "answer": None, "refused": None}, {}, "took more than 25 ms to answer a tty"),  # a report without the time
    ({"refused": 2}, {}, "refused or dropped a tty's bytes (2) in the ready line's second"),
    ({}, {"late_run": 1, "answer_ms": 26.0}, "took 26 ms to answer a tty " + gate.GAP),
    ({}, {"answer_ms": 26.0}, None),  # past wait_ms, not counted late: the device's own time
])
def test_a_death_after_the_worlds_own_late_answer_is_void_and_on_a_healthy_host_scored(ready_row, gap, why) -> None:
    """The world late at t 0.3 s, in the ready line's second, which the gate judges
    no symptom in, and turtlebot3_node's death at 0.7 s, its loop silent to the end. On a robot with no login whose
    death is scored (`scored_deaths`), the silent loop goes with the death (F8), so the death must be void itself: the
    world's lateness, refusals and drops before it are never the solver's. A death on a healthy host stays scored."""
    robot = replace(ROBOT, login=None, scored_deaths=("loop",))
    silent = [row(t, loop=0) for t in range(12, 20)]
    ready = row(10, lag=900.0, loop=3, **ready_row)
    if ready[9] is None:
        ready = ready[:9]  # a report from before the answers' time was reported
    r = report(ready, *silent, exits={"spawner": (0, 9.0), "loop": (-6, 11.1)})
    r["gap"] = {**GAP, **gap}
    verdict = gate.judge(r, robot, READY_NS)
    if why is None:
        assert verdict["void"] is None, verdict
        (died,) = verdict["scored"]
        assert (died["failure"], died["t_s"], [(s["failure"], s["seconds"]) for s in died["then"]]) == (
            "died", 0.6, [("loop_slow", 7)]), verdict
    else:
        assert verdict["scored"] == [] and verdict["void"]["failure"] == "died", verdict
        assert verdict["void"]["t_s"] == 0.6 and why in verdict["void"]["why"], verdict  # its second, from 0.6 s
    later = report(row(10, lag=900.0, loop=3, **ready_row), exits={"spawner": (0, 9.0), "loop": (-6, 14.1)})
    verdict = gate.judge({**later, "gap": r["gap"]}, robot, READY_NS)  # past the lookback: the solver's
    assert verdict["void"] is None and [s["failure"] for s in verdict["scored"]] == ["died"], verdict


def test_bytes_dropped_in_a_deaths_own_second_are_its_dead_readers_and_leave_it_scored() -> None:
    robot = replace(ROBOT, login=None, scored_deaths=("loop",))
    exits = {"spawner": (0, 9.0), "loop": (-6, 11.1)}
    own = gate.judge({**report(row(11, refused=3), exits=exits), "gap": GAP}, robot, READY_NS)
    assert own["void"] is None and [s["failure"] for s in own["scored"]] == ["died"], own
    before = gate.judge({**report(row(11, refused=3), exits={**exits, "loop": (-6, 12.1)}), "gap": GAP}, robot, READY_NS)
    assert before["void"]["failure"] == "died" and "refused or dropped" in before["void"]["why"], before


def test_a_solvers_refused_frames_never_excuse_its_own_death_and_a_failed_model_voids_the_run() -> None:
    """On a robot with a login the solver writes the tty: a refused frame in the second before a death leaves it scored,
    and in the gap too. The world's own failure there is void, by name, with a death or none, and in the ready line's
    second, which the gate judges nothing in, it voids a death after it. With no login a refusal still does."""
    exits = {"spawner": (0, 9.0), "loop": (-9, 13.1)}
    gap = {**GAP, "tty_refused": 2, "tty_failed": 0}
    own = gate.judge({**report(row(12, refused=1), exits=exits), "gap": gap}, ROBOT, READY_NS)
    assert own["void"] is None and [s["failure"] for s in own["scored"]] == ["died"], own
    maker = replace(ROBOT, login=None, scored_deaths=("loop",))
    programs = gate.judge(report(row(12, refused=1), exits=exits), maker, READY_NS)
    assert programs["void"]["failure"] == "died" and "refused or dropped" in programs["void"]["why"], programs
    for robot in (ROBOT, maker):
        for died in (exits, None):
            failed = gate.judge(report(row(13, failed=2), exits=died), robot, READY_NS)
            assert failed["void"]["failure"] == "tty_failed" and failed["void"]["t_s"] == pytest.approx(2.6), failed
            assert failed["void"]["cause"] == "rtb"  # so it lowers no count of stacks on the machine
        in_gap = gate.judge({**report(), "gap": {**gap, "tty_failed": 1}}, robot, READY_NS)
        assert in_gap["void"]["failure"] == "tty_failed" and gate.GAP in in_gap["void"]["why"], in_gap
        ready = gate.judge(report(row(10, lag=900.0, loop=3, failed=1), exits={**exits, "loop": (-9, 11.1)}), robot, READY_NS)
        assert ready["void"]["failure"] == "died" and "model failed (1)" in ready["void"]["why"], ready


def test_a_report_from_before_refusals_and_failures_were_apart_is_judged_as_it_was() -> None:
    exits = {"spawner": (0, 9.0), "loop": (-9, 13.1)}
    old = report(row(12, refused=1), exits=exits)
    old["seconds"] = [r[:12] for r in old["seconds"]]
    verdict = gate.judge(old, ROBOT, READY_NS)
    assert verdict["void"]["failure"] == "died" and "refused or dropped" in verdict["void"]["why"], verdict


def test_a_gap_the_gate_would_void_fails_the_boot_so_no_solver_is_started_on_it(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    from rtb.core.ending import WorldBootFailed, read
    from rtb.hosts.realtime import BootFailed
    from rtb.hosts.realtime import kit as kits
    from rtb.hosts.realtime.kit import Gap, RealtimeKit

    monkeypatch.setattr(kits, "WORLD_OUT", str(tmp_path))

    class Kit(RealtimeKit):
        def build(self, *a, **k):
            raise NotImplementedError

    kit = Kit.__new__(Kit)  # only what `before_ready` reads
    kit.REALTIME = ROBOT
    kit.phase = Gap(SimpleNamespace(gap_so_far=lambda: {**GAP, "late_run": 4}, check=lambda: None))  # answers past 25 ms in a row
    with pytest.raises(BootFailed, match="answer_missed"):
        kit.before_ready()
    assert "answer_missed" in read(tmp_path).why and isinstance(read(tmp_path), WorldBootFailed)  # its host is told
    kit.phase = Gap(SimpleNamespace(gap_so_far=lambda: GAP, check=lambda: None, launcher_gone=True))
    with pytest.raises(BootFailed, match="robot_gone"):
        kit.before_ready()
    kit.phase = Gap(SimpleNamespace(gap_so_far=lambda: GAP, check=lambda: None, launcher_gone=False))
    kit.before_ready()


@pytest.mark.contract
@pytest.mark.parametrize("gone, exits, why", [
    (True, {}, "^the robot's launcher has gone, in the boot$"),
    (False, {"spawner": 0, "loop": 0}, "(?s)^units exited in the boot: {'loop': 0}\nloop: loop's last words$"),
    (False, {"spawner": 1}, "(?s)^units exited in the boot: {'spawner': 1}\nspawner: spawner's last words$"),
    (False, {"spawner": 0, "relay": 0}, "(?s)^units exited in the boot: {'relay': 0}\nrelay: relay's last words$"),
    (False, {"spawner": 0}, None)], ids=["launcher", "program", "spawner fails", "relay", "spawner done"])
def test_what_fails_any_robots_boot_fails_it_at_once_by_name_though_its_kit_says_it_is_up(
        monkeypatch, tmp_path, gone, exits, why) -> None:
    """A kit's `booted` needn't look, and one that says the robot is up doesn't hide it: the launcher's going, a program
    or RTB's relay that ended, a spawner that failed, each with its log. A spawner that ended with 0 is as it should be.
    Each kit had its own look at its units, and one whose kit forgot it cost the boot's whole limit, or was never seen.
    The host is told by type, whatever program runs the world (here none of `python -m rtb.trial`)."""
    import sys
    from types import SimpleNamespace

    from rtb.core.ending import WorldBootFailed, read
    from rtb.hosts.realtime import HOLD, BootFailed
    from rtb.hosts.realtime import kit as kits
    from rtb.hosts.realtime.kit import RealtimeKit

    monkeypatch.setattr(kits, "WORLD_OUT", str(tmp_path))

    class Kit(RealtimeKit):
        DEVICES = "none"
        unavailable = staticmethod(lambda: None)  # as in a stack's world

        def build(self, *a, **k):
            raise NotImplementedError

        def booted(self, host):
            return True

    class Host:
        launcher_gone = gone

        def __init__(self, *a, **k):
            self.exits = exits

        def meet(self):
            pass

        def power_on(self):
            pass

        def check(self):
            pass

        def open_gap(self):
            pass

        def log(self, name):
            return f"{name}'s last words".encode()

    monkeypatch.setitem(sys.modules, "rtb.hosts.realtime.client", SimpleNamespace(HostClient=Host))
    monkeypatch.delenv(HOLD, raising=False)
    kit = Kit.__new__(Kit)
    kit.REALTIME = replace(ROBOT, reference_units=(Unit("relay", ("relay",), "pi", ends=True),))
    kit.step_ns, kit.options, kit.data, kit.tables = 2_000_000, {}, SimpleNamespace(time=0.0), None
    with pytest.raises(BootFailed, match=why) if why else nullcontext() as failed:
        kit.start(None, 0)
    assert read(tmp_path) == (WorldBootFailed(str(failed.value)) if why else None)


@pytest.mark.host  # in this process, with no running robot: the world lane would boot a stack for each
@pytest.mark.parametrize("robot", REALTIME_KITS)
def test_a_real_time_kits_start_outside_a_stack_is_refused_by_name_before_it_makes_a_client(monkeypatch, robot) -> None:
    """The base's one check, which the world lane asks too: the robot's programs need its container. LeKiwi, the
    Microduck and the Pupper went on to make a client, and waited for a launcher that can't be there."""
    import mujoco
    import numpy as np

    from rtb.hosts.realtime import kit as kits
    from rtb.hosts.realtime.client import HostClient
    from rtb.kits import kit_module

    monkeypatch.setattr(kits, "in_a_stack", lambda: False)
    monkeypatch.setattr(HostClient, "__init__", lambda *a, **k: pytest.fail("a client made outside a stack"))
    spec = mujoco.MjSpec()
    kit = kit_module(robot).Kit({})
    kit.build(spec, "", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    kit.bind(model, data, "", np.random.default_rng(0))
    mujoco.mj_forward(model, data)
    try:
        with pytest.raises(RuntimeError, match=f"^{robot}: its programs run in a robot's container"):
            kit.start(None, 0)
    finally:
        kit.close()


@pytest.mark.host
def test_a_stall_is_refused_under_the_seal_and_without_the_relay_and_is_no_option(monkeypatch) -> None:
    """The test-only fault (kit.py's `Stall`) is reachable from no scored run: no kit lists it among its options, `start`
    refuses it in a sealed world (`HOLD` in the environment) and on a run without RTB's relay, before any host is made, and
    on a reference's unsealed run, with the relay, it goes on to make one."""
    import sys
    from types import SimpleNamespace

    from rtb.hosts.realtime import HOLD
    from rtb.hosts.realtime import kit as kits
    from rtb.kits import kit_module

    for robot in REALTIME_KITS:
        assert "stall" not in kit_module(robot).Kit.KIT_OPTIONS, robot
        with pytest.raises(ValueError, match="stall"):
            kit_module(robot).Kit({"stall": 1})

    class Reached(Exception):
        pass

    def host(*a, **k):
        raise Reached

    class Kit(kits.RealtimeKit):
        DEVICES = "none"
        unavailable = staticmethod(lambda: None)  # as in a stack's world

        def build(self, *a, **k):
            raise NotImplementedError

    monkeypatch.setitem(sys.modules, "rtb.hosts.realtime.client", SimpleNamespace(HostClient=host))

    def stalled(**options):
        kit = Kit.__new__(Kit)
        kit.REALTIME, kit.step_ns, kit.options, kit.data, kit.tables = ROBOT, 2_000_000, options, SimpleNamespace(time=0.0), None
        kit.stall = kits.Stall(5.0, (1.0,))
        return kit

    monkeypatch.setenv(HOLD, "1")
    with pytest.raises(RuntimeError, match="stall"):  # sealed, relay or none
        stalled(relay=True).start(None, 0)
    monkeypatch.delenv(HOLD)
    with pytest.raises(RuntimeError, match="stall"):  # unsealed, but not a reference's run
        stalled().start(None, 0)
    with pytest.raises(Reached):  # a reference's run: the refusal is the only thing between it and the host
        stalled(relay=True).start(None, 0)


@pytest.mark.host
def test_stall_moments_are_one_a_window_by_the_seed_and_a_hold_is_made_once_a_moment() -> None:
    import time

    from rtb.hosts.realtime.kit import Stall, stall_moments

    moments = stall_moments(3, 0, 60.0)
    assert len(moments) == 3 and all(20 * n <= t < 20 * (n + 1) for n, t in enumerate(moments)), moments
    assert len({round(t % 20, 6) for t in moments}) == 3, moments  # each window draws its own
    assert stall_moments(3, 0, 60.0) == moments and stall_moments(3, 1, 60.0) != moments
    assert stall_moments(3, 0, 40.0) == moments[:2]  # the window's number and the seed alone set a moment
    once = stall_moments(1, 0, 130.0)
    assert len(once) == 3 and all(60 * n <= t < 60 * (n + 1) for n, t in enumerate(once)), once

    stall = Stall(5.0, (0.1, 0.2))
    stall.hold(0.05)
    assert stall.made == []  # before the first moment
    began = time.perf_counter()
    stall.hold(0.3)
    assert len(stall.made) == 1 and time.perf_counter() - began >= 0.005  # one hold a call, however late the step
    stall.hold(0.3)
    stall.hold(0.4)
    assert [t for t, _ in stall.made] == [0.3, 0.3] and all(ms >= 5.0 for _, ms in stall.made), stall.made


@pytest.mark.host
def test_a_stall_holds_from_the_episodes_first_step_and_never_in_the_boot(monkeypatch, tmp_path) -> None:
    """The boot's steps (`control` is called through them) are not held, though their times are past the stall's moment; the
    episode's first step is, and the report of a stalled run says so."""
    import sys
    from types import SimpleNamespace

    from rtb.hosts.realtime import HOLD
    from rtb.hosts.realtime import kit as kits

    class Host:
        launcher_gone, t0 = False, 0
        steps = 0

        def __init__(self, *a, **k):
            self.exits = {}

        def meet(self):
            pass

        def power_on(self):
            pass

        def check(self):
            pass

        def advance(self, t_ns):
            Host.steps += 1

        def open_gap(self):
            pass

        def close_gap(self):
            pass

    class Kit(kits.RealtimeKit):
        DEVICES = "none"
        unavailable = staticmethod(lambda: None)  # as in a stack's world

        def build(self, *a, **k):
            raise NotImplementedError

        def booted(self, host):
            return Host.steps >= 3

    monkeypatch.setitem(sys.modules, "rtb.hosts.realtime.client", SimpleNamespace(HostClient=Host))
    monkeypatch.setattr(kits, "WORLD_OUT", str(tmp_path))
    monkeypatch.setattr(kits, "diverged", SimpleNamespace(step=lambda m, d: setattr(d, "time", d.time + 0.002)))
    monkeypatch.delenv(HOLD, raising=False)
    kit = Kit.__new__(Kit)
    kit.REALTIME, kit.step_ns, kit.options, kit.data, kit.model = ROBOT, 2_000_000, {"relay": True}, SimpleNamespace(time=0.0), None
    kit.tables = None
    kit.stall = kits.Stall(1.0, (0.0,))  # due from the episode's 0
    kit.start(None, 0)
    assert Host.steps == 3 and kit.stall.made == [], "the boot was held"
    kit.control(0.0)
    assert [t for t, _ in kit.stall.made] == [0.0]
    kit.control(0.002)
    assert len(kit.stall.made) == 1


@pytest.mark.contract
@pytest.mark.parametrize("sealed", [True, False])
def test_the_gaps_window_opens_once_after_the_seals_hold_and_closes_at_the_first_step(monkeypatch, tmp_path, sealed) -> None:
    """The gap's window (the report's `gap`, which the gate judges) opens at the boot's end, or under the seal at its mark
    after the hold's steps, and closes at the episode's first step. Before, the hold's first step ended the window and nothing
    opened it again, so the gate saw nothing of the mark to the first step on every sealed run (the code review of 10
    November). A unit that dies at the hold's last look fails the boot, since the gate judges deaths only from the gap on,
    and leaves no episode to report: before, the boot's anchor read as the episode's and the gate judged the boot."""
    import sys
    from types import SimpleNamespace

    from rtb.hosts.realtime import AGENT_SET, BOOTED, HOLD, BootFailed
    from rtb.hosts.realtime import kit as kits

    seal = {"marks_at": 60, "dies": {}}  # the step at which the seal marks AGENT_SET (120 ms in), and what dies then

    class Host:
        launcher_gone, open, t0 = False, False, 0

        def __init__(self, *a, **k):
            self.exits, self.did = {}, []

        def meet(self):
            pass

        def power_on(self):
            pass

        def check(self):
            pass

        def advance(self, t_ns):
            self.did.append("step")
            if self.did.count("step") == seal["marks_at"]:
                (tmp_path / AGENT_SET).write_text("")
                self.exits.update(seal["dies"])

        def log(self, name):
            return b""

        def open_gap(self):
            self.open = True
            self.did.append("gap")

        def close_gap(self):
            self.open = False
            self.did.append("end")

    class Kit(kits.RealtimeKit):
        DEVICES = "none"
        unavailable = staticmethod(lambda: None)  # as in a stack's world

        def build(self, *a, **k):
            raise NotImplementedError

        def booted(self, host):
            return host.did.count("step") >= 3

    monkeypatch.setitem(sys.modules, "rtb.hosts.realtime.client", SimpleNamespace(HostClient=Host))
    monkeypatch.setattr(kits, "WORLD_OUT", str(tmp_path))
    monkeypatch.setattr(kits, "diverged", SimpleNamespace(step=lambda m, d: setattr(d, "time", d.time + 0.002)))
    if sealed:
        monkeypatch.setenv(HOLD, "1")
    else:
        monkeypatch.delenv(HOLD, raising=False)

    def made():
        kit = Kit.__new__(Kit)
        kit.REALTIME, kit.step_ns, kit.options, kit.data, kit.model = ROBOT, 2_000_000, {}, SimpleNamespace(time=0.0), None
        kit.tables = None
        return kit

    kit = made()
    kit.start(None, 0)
    did = kit.host.did
    assert did[-1] == "gap" and did.count("gap") == 1 and kit.host.open, did  # open while the episode is made
    assert did.count("step") > seal["marks_at"] if sealed else did.count("step") == 3, did  # the boot's 3, and the hold's
    assert (tmp_path / BOOTED).exists()
    kit.control(0.0)  # the episode's first step
    assert did[-2:] == ["end", "step"] and not kit.host.open and kit.in_episode, did
    if sealed:
        (tmp_path / AGENT_SET).unlink()
        seal["dies"] = {"loop": -6}  # at the step the seal marks it: the next look sees both
        failed = made()
        with pytest.raises(BootFailed, match="units exited in the seal's setup"):
            failed.start(None, 0)
        assert failed.report() == {}, "a boot that failed is no episode: nothing for the gate to judge"


def test_a_program_that_dies_in_the_gap_voids_the_run() -> None:
    robot = replace(ROBOT, login=None, scored_deaths=("loop",))
    for at, failure in ((10.37, "died"), (10.2, None)):  # in the gap: no solver can have acted; in the boot: boot's
        verdict = gate.judge({**report(exits={"spawner": (0, 9.0), "loop": (-6, at)}), "gap": GAP}, robot, READY_NS)
        assert (verdict["void"] or {}).get("failure") == failure and verdict["scored"] == [], (at, verdict)
        if failure:
            assert verdict["void"]["why"] == f"loop exited -6 {gate.GAP}, before any solver could act", verdict


@pytest.mark.parametrize("login", [ROBOT.login, None])
@pytest.mark.parametrize("cap", ["max 100000", None, "200000 100000"])  # no limit, no controller, another limit
def test_a_robot_no_longer_held_to_its_cpus_is_void_by_name_login_or_none(login, cap) -> None:
    robot = replace(ROBOT, login=login)
    samples = [{**s, "cap": "100000 100000"} for s in robot_cpu()]
    assert gate.judge(report(), robot, READY_NS, robot_cpu=samples)["void"] is None
    for s in samples:
        if s["t"] >= T0_WALL_S + 14:
            s["cap"] = cap
    void = gate.judge(report(), robot, READY_NS, robot_cpu=samples)["void"]
    assert void["failure"] == "cap_lost" and void["t_s"] == pytest.approx(3.6) and str(cap) in void["why"], void


def test_the_robots_wait_is_its_throttled_time_when_that_is_more_than_psi_says() -> None:
    samples = robot_cpu()
    for s in samples:  # CFS's throttled time, 60 ms in the interval from 13.5 s, with PSI's flat
        s["throttled_us"] = 60_000 if s["t"] >= T0_WALL_S + 14.5 else 0
    mine = gate.robot_intervals(samples, round(T0_WALL_S * 1e9))
    assert mine[12:15] == [(12.5, 13.5, 2.0, 0.2, False), (13.5, 14.5, 60.0, 0.2, False), (14.5, 15.5, 2.0, 0.2, False)], mine


@pytest.mark.parametrize("layout", ["docker/{id}", "system.slice/docker-{id}.scope"])  # cgroupfs's, systemd's
def test_the_hosts_sampler_reads_the_robots_cgroup_by_its_id_into_lines_the_gate_reads(tmp_path, monkeypatch, layout):
    """cgsample.py, in the stack's sampler container: the robot's cgroup found by its container's id under either of
    Docker's drivers, its PSI `some` total, cpu.stat and limit read each look into a line of the stack's `ROBOT_CPU`, which
    the gate takes; a limit the kernel no longer shows, a line still says so; a cgroup it can't find, it says so there."""
    from rtb.hosts.realtime import cgsample

    cid = "ab" * 32
    cgroup = tmp_path / layout.format(id=cid)
    cgroup.mkdir(parents=True)
    (cgroup / "cpu.pressure").write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=1500\n"
                                         "full avg10=0.00 avg60=0.00 avg300=0.00 total=900\n", encoding="ascii")
    (cgroup / "cpu.stat").write_text("usage_usec 250000\nuser_usec 200000\nsystem_usec 50000\nnr_periods 40\n"
                                     "nr_throttled 3\nthrottled_usec 41000\n", encoding="ascii")
    (cgroup / "cpu.max").write_text("400000 100000\n", encoding="ascii")
    assert Path(cgsample.find(cid, str(tmp_path))) == cgroup
    monkeypatch.setattr(cgsample, "LOOK_S", 0.05)
    out = tmp_path / "robot_cpu.jsonl"
    assert cgsample.sample(cid, str(out), str(tmp_path), looks=2) == 0
    lines = [json.loads(s) for s in out.read_text(encoding="ascii").splitlines()]
    assert [{k: v for k, v in s.items() if k != "t"} for s in lines] == [
        {"some_us": 1500, "usage_us": 250000, "nr_throttled": 3, "throttled_us": 41000, "cap": "400000 100000"}] * 2, lines
    assert gate.robot_intervals(lines, round((lines[0]["t"] - 5.0) * 1e9))  # the gate's own reading of them

    (cgroup / "cpu.max").unlink()
    assert cgsample.sample(cid, str(out), str(tmp_path), looks=1) == 0
    assert json.loads(out.read_text(encoding="ascii").splitlines()[-1])["cap"] is None

    (cgroup / "cpu.max").write_text("max 100000\n", encoding="ascii")
    (cgroup / "cpu.pressure").unlink()  # a kernel with PSI off: the cgroup's there, so it says so, and still reads the limit
    assert cgsample.sample(cid, str(out), str(tmp_path), looks=1) == 0
    last = json.loads(out.read_text(encoding="ascii").splitlines()[-1])
    assert "cpu.pressure" in last["missing"] and last["cap"] == "max 100000", last
    t0_wall_ns, rows = round((last["t"] - 5.5) * 1e9), [[3], [8]]  # the seconds judged: the sample's the 5th
    assert gate._cap_lost([last], 4, t0_wall_ns, rows, 0.0)[0]["failure"] == "cap_lost"

    monkeypatch.setattr(cgsample, "FIND_S", 0.0)
    assert cgsample.sample("cd" * 32, str(out), str(tmp_path)) == 1
    assert "no cgroup for cdcdcdcdcdcd" in json.loads(out.read_text(encoding="ascii").splitlines()[-1])["missing"]


def test_the_last_seconds_rate_short_runs_of_late_answers_and_the_vms_clock_corrections_pass() -> None:
    verdict = gate.judge(report(row(19, loop=5), row(15, late=3), row(16, step=-10.6)), ROBOT, READY_NS)
    assert verdict["void"] is None and verdict["scored"] == []


def test_the_classifier_makes_a_void_run_invalid_and_notes_a_scored_symptom() -> None:
    audit = (Usage(), {}, [], [])
    void = {"plant": {"gate": gate.judge(report(row(12, lag=80.0)), ROBOT, READY_NS)}, "clock": {"lag_flagged": True},
            "client_connected": True}
    record = {"problems": [], "notes": []}
    classify(record, void, "")
    assert not record["valid"] and record["problems"] == [f"void, world_late: {void['plant']['gate']['void']['why']}"]

    scored = {"plant": {"gate": gate.judge(report(row(14, loop=30), row(15, loop=20)), ROBOT, READY_NS)},
              "client_connected": True}
    record = {"problems": [], "notes": []}
    classify(record, scored, "")
    assert record["valid"] and any(n.startswith("loop_slow from 3.6 s, in 2 s") for n in record["notes"]), record["notes"]

    host_void = {"void": {"failure": "disk_cap", "why": "the robot's container wrote too much"}, "client_connected": True}
    record = {"problems": [], "notes": []}
    classify(record, host_void, "")
    assert not record["valid"] and record["problems"] == ["void, disk_cap: the robot's container wrote too much"]


MICRODUCK_API = ("robotd", "configd", "mediad", "tofd", "updaterd")  # the daemons the robot's API reaches


@pytest.mark.contract
def test_the_microducks_realtime_lists_the_five_daemons_its_api_reaches_as_scored_deaths() -> None:
    from rtb.robots.microduck import kit as microduck

    robot = microduck.REALTIME
    assert set(robot.scored_deaths) == set(MICRODUCK_API) and len(robot.scored_deaths) == len(MICRODUCK_API)
    assert set(robot.scored_deaths) <= {u.name for u in robot.units}  # each is a unit the robot starts
    assert robot.login is None
    owned = {u.name for u in (*robot.units, *robot.reference_units)} - set(MICRODUCK_API)
    assert {"feed", "relay"} <= owned and not owned & set(robot.scored_deaths)  # RTB's own are not the solver's to end


def test_a_microduck_daemon_that_dies_on_a_healthy_host_is_scored_and_rtbs_own_unit_is_void() -> None:
    from rtb.robots.microduck import kit as microduck

    robot = microduck.REALTIME
    quiet = [row(t, loop=100) for t in range(20) if t != 10]  # the loop's 75 a second met in every second judged
    for daemon in MICRODUCK_API:
        scored = gate.judge(report(*quiet, exits={daemon: (-9, 14.2)}), robot, READY_NS)
        assert scored["void"] is None and [s["failure"] for s in scored["scored"]] == ["died"], (daemon, scored)
    own = gate.judge(report(*quiet, exits={"feed": (-9, 14.2)}), robot, READY_NS)
    assert own["void"]["failure"] == "died" and "no solver can log in" in own["void"]["why"], own


def test_stall_experiment_keeps_device_failures_and_unrelated_lag():
    from rtb.testing.staleness import without_stall_lag

    raw = report(row(12, lag=150), row(13, lag=85), row(15, lag=80))
    assert gate.judge(raw, ROBOT, READY_NS)["void"]["failure"] == "world_late"
    masked = without_stall_lag(raw, {12, 13})
    assert gate.judge(masked, ROBOT, READY_NS)["worst"]["lag_ms"] == 80
    assert gate.judge(raw, ROBOT, READY_NS)["worst"]["lag_ms"] == 150
    for kwargs in ({"seconds": report(row(12, lag=150, unread=80))["seconds"]},
                   {"gap": {**GAP, "unread_ms": 80}}):
        data = {**report(row(12, lag=150)), **kwargs}
        assert gate.judge(without_stall_lag(data, {12, 13}), ROBOT, READY_NS)["void"]["failure"] == "devices_late"
