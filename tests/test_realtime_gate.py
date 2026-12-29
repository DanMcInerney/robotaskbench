"""The real-time host's verdict (rtb/hosts/realtime/gate.py): what the world saw of a run makes it void where the machine
or RTB failed, and counts against the solver where only a solver can have done it."""

from __future__ import annotations

from dataclasses import replace

import pytest

from rtb.hosts.realtime import I2c, Limits, Realtime, Serial, Unit, gate
from rtb.robots.microduck.kit import REALTIME as MICRODUCK
from rtb.robots.turtlebot3.realtime import realtime as burger
from rtb.trial.classify import classify

GIB = 2**30
LOOP, TTY = "/dev/i2c-1", "/dev/ttyS2"
ROBOT = Realtime("lekiwi", cpus=1, memory="1g", nodes=(I2c(LOOP, "i2c", bus_hz=100_000, nack_errno=121), Serial(TTY, "dialout")),
                 units=(Unit("loop", ("loop",), "pi"), Unit("spawner", ("spawner",), "pi", ends=True)), login="/run/rtb-login",
                 limits=Limits(lag_ms=75.0, loop=LOOP, loop_hz=45, wait_ms=25.0, late_run=4))
CLOSED = replace(ROBOT, login=None)  # no solver can log in to it
REACHED = replace(CLOSED, scored_deaths=("loop",))  # nor to this one, whose program a solver reaches over the network
DRIVEN = replace(CLOSED, scored_deaths=("loop", "spawner"), limits=replace(ROBOT.limits, loop_unit="loop"))
NO_LOOP = replace(ROBOT, units=(), limits=replace(ROBOT.limits, loop=None, loop_hz=0))
READY_NS = 10_400_000_000  # the ready line at 10.4 s: second 10 is the boot's, and 11 on are judged
T0_WALL_S = 1_762_300_000.0  # power-on on the wall clock
GAP = {"from_s": 10.34, "to_s": 10.4, "late_run": 0, "answer_ms": 1.0, "tty_refused": 0, "unread_ms": 5.0, "tty_failed": 0}


def row(t, lag=2.0, stall=1.0, step=0.01, loop=50, late=0, answer=1.0, refused=0, unread=5.0, failed=0):
    """A second's row, as client.py's `HostClient.report` has it."""
    return {"t": t, "lag_ms": lag, "stall_ms": stall, "clock_step_ms": step, "arrived": [loop, 50], "late_run": late,
            "answer_ms": answer, "tty_refused": refused, "unread_ms": unread, "tty_failed": failed}


def report(*changed, exits=None, seconds=20):
    """A healthy run's, but for the rows in `changed`. `exits`: each unit's code and when it ended."""
    rows = {t: row(t) for t in range(seconds)} | {10: row(10, lag=900.0, loop=3)} | {r["t"]: r for r in changed}
    exits = exits or {"spawner": (0, 9.0)}
    return {"seconds": [rows[t] for t in sorted(rows)], "exits": {k: c for k, (c, _) in exits.items()},
            "exit_s": {k: s for k, (_, s) in exits.items()}, "t0_wall_ns": round(T0_WALL_S * 1e9)}


def windows(waits=None, missing=(), behind_s=0.0):
    """A Windows host's samples of its wait for the VM's CPUs, by its clock, one at the end of each second."""
    return [{"t": T0_WALL_S + t + 1.0 - behind_s, "total": (waits or {}).get(t, 2000.0), "max": 0.0}
            for t in range(20) if t not in missing]


def cpu(waits=None, used=0.2, upto=21, throttled=(), held=None, cap=None, kills=None, mem_gb=1.2):
    """A container's samples (cgsample.py), one in the middle of each second. From second `t`'s sample to the next it
    waited `waits[t]` ms for a CPU, was held to its quota for `held[t]` ms, and used `used` CPUs, or `used(t)`. `kills[t]`
    are the limits reached and the kills made by second `t`'s, of a container of 8 GiB holding `mem_gb`; `cap`: its
    `cpu.max` from second 14 on, in a list."""
    samples = []
    now = dict.fromkeys(("some_us", "usage_us", "nr_throttled", "throttled_us"), 0)
    oom = oom_kill = 0
    for t in range(upto):
        line = {"t": T0_WALL_S + t + 0.5, **now}
        if kills is not None:
            oom, oom_kill = oom + kills.get(t, (0, 0))[0], oom_kill + kills.get(t, (0, 0))[1]
            line |= {"mem": round(mem_gb * GIB), "mem_max": str(8 * GIB), "mem_some_us": 0, "oom": oom, "oom_kill": oom_kill}
        if cap is not None:
            line["cap"] = cap[0] if t >= 14 else "100000 100000"
        samples.append(line)
        now["some_us"] += round((waits or {}).get(t, 2.0) * 1000)
        now["usage_us"] += round((used(t) if callable(used) else used) * 1e6)
        now["nr_throttled"] += t in throttled
        now["throttled_us"] += round((held or {}).get(t, 0) * 1000)
    return samples


def stalls(late=None, missing=(), **said):
    """The stall canary's lines, one at the end of each second: its latest wake-up `late[t] = (ms, CPU)` there."""
    lines = []
    for t in (t for t in range(21) if t not in missing):
        ms, on = (late or {}).get(t, (0.2, 3))
        lines.append({"t": T0_WALL_S + t + 1.0, "from": T0_WALL_S + t, "class": "FIFO", "late_us": round(ms * 1000),
                      "cpu": on, "at": T0_WALL_S + t + 0.5, "max_us": [100, round(ms * 1000)], "mean_us": 40.0, **said})
    return lines


def died(unit="loop", at=14.2, code=-6):
    return {"spawner": (0, 9.0), unit: (code, at)}


def gone(oom, oom_kill, before=None):
    """The robot's samples to the end of its container, by when the cgroup above counted this many more."""
    return [*cpu(upto=15, kills=before), {"t": T0_WALL_S + 15.0, "gone": {"oom": oom, "oom_kill": oom_kill}}]


def judged(robot, *rows, exits=None, seconds=20, gap=None, said=None, **samples):
    return gate.judge({**report(*rows, exits=exits, seconds=seconds), "gap": gap, **(said or {})}, robot, READY_NS, **samples)


def case(what, robot, *rows, void=None, why="", at=None, scored=(), **run):
    """`void`: the failure that voids the run, or None for one that counts, with the symptoms `scored`."""
    return pytest.param(robot, rows, run, (void, why, at, list(scored)), id=what)


SLOW = row(14, loop=30)
SILENT = (row(13, loop=6), *(row(t, loop=0) for t in range(14, 21)))  # a loop that falls at 13 s and stays silent
FULL = cpu(used=0.95)
STALL = {14: (80.0, 2)}
BUSY = cpu({13: 45.0, 14: 45.0})

WORLD = [  # void whoever the solver is
    case("the world late", ROBOT, row(12, lag=80.0), void="world_late", at=1.6),
    case("the wall clock stepped", ROBOT, row(13, step=-400.0), void="clock_stepped", at=2.6),
    case("a VM's small clock corrections", ROBOT, row(16, step=-10.6)),
    case("a fd unread for as long as the robot allows", ROBOT, row(12, unread=75.0)),
    case("a fd unread for longer, before the slow loop it made", CLOSED, row(12, unread=75.5, loop=30), void="devices_late",
         why="75.5 ms between two looks", at=1.6),
    case("a tty's model failed", ROBOT, row(13, failed=2), void="tty_failed", at=2.6),
    case("a tty's model failed, then a program died", REACHED, row(13, failed=2), exits=died(), void="tty_failed"),
    case("the devices process failed, named before all else", ROBOT, row(12, lag=80.0), void="devices_failed", at=3.6,
         why="exit -9", said={"devices_failed": {"t_s": 14.2, "why": "the devices process ended (exit -9)"}}),
    case("the robot no longer held to its CPUs", ROBOT, robot_cpu=cpu(cap=["max 100000"]), void="cap_lost", at=3.6,
         why="max 100000"),
    case("held to others", CLOSED, robot_cpu=cpu(cap=["200000 100000"]), void="cap_lost"),
    case("with no limit to read", ROBOT, robot_cpu=cpu(cap=[None]), void="cap_lost"),
    case("held to its own", CLOSED, robot_cpu=cpu(cap=["100000 100000"])),
    case("the world's late answer, named before the slow loop it made", DRIVEN, *SILENT, row(13, loop=13, late=4, answer=36.3),
         exits=died(at=15.4), seconds=22, void="answer_missed", at=2.6),
    case("and the world's lag before both", DRIVEN, row(13, loop=13, late=4, answer=36.3, lag=80.0), void="world_late"),
]
GAPS = [  # between the boot's end and the episode's 0 no solver can act
    case("a fd unread in the gap", ROBOT, gap={**GAP, "unread_ms": 76.0}, void="devices_late", at=0.0, why=gate.GAP),
    case("a tty's model failed in the gap", CLOSED, gap={**GAP, "tty_failed": 1}, void="tty_failed", at=0.0, why=gate.GAP),
    case("answers late in the gap, and a death at 0", REACHED, exits=died(at=10.4), gap={**GAP, "late_run": 4},
         void="answer_missed", at=0.0, why=f"4 of a tty's answers in a row took more than 25 ms to go out {gate.GAP}"),
    case("a death at 0 after a healthy gap", REACHED, exits=died(at=10.4), gap=GAP, scored=["died"]),
    case("a death in the gap", REACHED, exits=died(at=10.37), gap=GAP, void="died", at=0.0, why="before any solver could act"),
    case("a death in the boot, which judges it itself", REACHED, exits=died(at=10.2), gap=GAP),
]
SYMPTOMS = [
    case("a slow last second, which may not be whole", ROBOT, row(19, loop=5)),
    case("fewer late answers in a row than fail a robot", ROBOT, row(15, late=3)),
    case("a loop a login stopped, on a busy host", ROBOT, *(row(t, loop=0, stall=39.0) for t in range(14, 20)),
         exits=died(code=-9), scored=["died", "loop_slow"]),
    case("a death a solver reaches", REACHED, exits=died(), scored=["died"]),
    case("the same, the host starved the second before", REACHED, row(13, stall=gate.STARVED_MS), exits=died(), void="died",
         why="the world waited"),
    case("a death it doesn't reach", REACHED, exits=died("spawner", 14.5, 1), void="died", why="no solver can log in"),
    case("a slow loop starved in the middle", ROBOT, *(row(t, loop=30) for t in range(12, 20)),
         row(15, loop=30, stall=gate.STARVED_MS), scored=["loop_slow"]),
    case("a slow loop starved at its onset", ROBOT, row(11, stall=gate.STARVED_MS), *(row(t, loop=30) for t in range(12, 20)),
         void="loop_slow", why="the world waited"),
    case("the world's own wait unread", ROBOT, row(13, stall=None), row(14, stall=None, loop=30), void=gate.UNSEEN, why="PSI"),
    case("unread at the onset alone", ROBOT, row(14, stall=None, loop=30), void=gate.UNSEEN, why="PSI"),
    case("the Burger's late answer", burger(), row(14, late=1), void="answer_missed", why="took more than 32.1 ms to go out"),
]
WINDOWS = [
    case("Windows starved the VM two seconds before", ROBOT, SLOW, host_wait=windows({12: gate.HOST_WAIT_NS}), scored=["loop_slow"]),
    case("Windows starved it the second before", ROBOT, SLOW, host_wait=windows({13: gate.HOST_WAIT_NS}), void="loop_slow",
         why="Windows kept the VM's CPUs waiting"),
    case("Windows not sampled then", ROBOT, SLOW, host_wait=windows(missing=(13, 14)), void=gate.UNSEEN, why="wasn't sampled"),
    case("Windows' clock behind the VM's", ROBOT, SLOW, host_wait=windows({13: gate.HOST_WAIT_NS}, behind_s=1.5),
         host_clock_s=1.5, void="loop_slow", why="Windows kept the VM's CPUs waiting"),
    case("Windows' clock not measured", ROBOT, SLOW, host_wait=windows(), host_clock_s=None, void=gate.UNSEEN,
         why="wasn't measured"),
]
DEATHS = [  # and the robot's own container's wait for a CPU, sampled each second
    case("the robot waited well before", REACHED, exits=died(), robot_cpu=cpu({11: 40.0}), scored=["died"]),
    case("the robot waited in the second before", REACHED, exits=died(), robot_cpu=cpu({12: 40.0}), void="died",
         why="the robot waited 40 ms"),
    case("at its cap, so behind its own load", REACHED, exits=died(), robot_cpu=cpu({12: 40.0}, used=0.95), scored=["died"]),
    case("in the death's own second, as its core was captured", REACHED, exits=died(), robot_cpu=cpu({13: 33.8}),
         scored=["died"]),
    case("the sampler stopped", REACHED, exits=died(), robot_cpu=cpu(upto=12), void=gate.UNSEEN, why="robot's own wait"),
    case("the sampler found nothing", REACHED, exits=died(), void=gate.UNSEEN, why="robot's own wait",
         robot_cpu=[{"t": T0_WALL_S + 1.0, "missing": "no cgroup for 0123456789ab"}]),
    case("a login's processes, which may make it wait at will", ROBOT, exits=died(), robot_cpu=cpu({12: 40.0}), scored=["died"]),
    # what the world did to a program in the seconds before its death
    case("the world late in the ready line's second", REACHED, row(10, late=1, answer=26.0), exits=died(at=11.1), void="died",
         at=0.6, why="took 26 ms to answer a tty in the ready line's second, past the 25 ms"),
    case("its own device slow then", REACHED, row(10, answer=26.0), exits=died(at=11.1), scored=["died"]),
    case("the world late in the gap", REACHED, gap={**GAP, "late_run": 1, "answer_ms": 26.0}, exits=died(at=11.1), void="died",
         why=f"took 26 ms to answer a tty {gate.GAP}"),
    case("the world late long before", REACHED, row(10, late=1, answer=26.0), exits=died(), gap=GAP, scored=["died"]),
    case("a tty's bytes refused", REACHED, row(10, refused=2), exits=died(at=11.1), void="died",
         why="refused or dropped a tty's bytes (2) in the ready line's second"),
    case("the bytes its dead reader didn't take", REACHED, row(14, refused=3), exits=died(), scored=["died"]),
    case("bytes a login wrote", ROBOT, row(13, refused=1), gap={**GAP, "tty_refused": 2}, exits=died(), scored=["died"]),
    case("a tty's model failed in the ready line's second", ROBOT, row(10, failed=1), exits=died(at=11.1), void="died",
         why="model failed (1)"),
]
FLOODS = [  # on a robot no solver can log in to, only a solver's traffic fills its computer
    *(case(f"{what}: {name}", CLOSED, *rows, exits=exits, robot_cpu=samples, void=why and name, why=why or "",
           scored=[] if why else [name])
      for name, rows, exits in (("loop_slow", [SLOW], None), ("died", [], died()))
      for what, samples, why in (
          ("full", FULL, None),
          ("throttled in a ramp", cpu({12: 900.0}, used=0.6, throttled=[12]), None),
          ("throttled in pulses", cpu({12: 40.0}, used=gate.ROBOT_THROTTLED_SHARE, throttled=[12]), None),
          ("throttled at low use", cpu({12: 40.0}, used=gate.ROBOT_THROTTLED_SHARE - 0.01, throttled=[12]), "the robot waited 40 ms"),
          ("half full", cpu(used=0.5), "no solver can log in"),
          ("half full and waiting", cpu({12: 40.0}, used=0.5), "the robot waited 40 ms"),
          ("not sampled", None, "no solver can log in"))),
    case("full from the second after", CLOSED, SLOW, robot_cpu=cpu({13: 30.7}, used=lambda t: 0.95 if t >= 15 else 0.3),
         scored=["loop_slow"]),
    case("full only later", CLOSED, SLOW, robot_cpu=cpu({13: 30.7}, used=lambda t: 0.95 if t >= 16 else 0.3), void="loop_slow",
         why="the robot waited 30.7 ms"),
    case("held to its quota with no wait shown", CLOSED, SLOW, robot_cpu=cpu(held={13: 60.0}), void="loop_slow",
         why="the robot waited 60 ms"),
    case("full, and the world's answer late", CLOSED, row(14, late=4), robot_cpu=FULL, void="answer_missed"),
    case("full, and the world late", CLOSED, row(14, lag=80.0), robot_cpu=FULL, void="world_late"),
]
CANARY = [
    case("a stall", ROBOT, canary=stalls({13: (212.0, 7)}), void="host_stalled", at=2.6,
         why="the stall canary on CPU 7 woke 212 ms late"),
    case("one just long enough", ROBOT, canary=stalls({13: (gate.STALL_MS, 7)}), void="host_stalled"),
    case("ordinary lateness", ROBOT, canary=stalls({13: (gate.STALL_MS - 0.1, 7)})),
    case("a stall in the boot", ROBOT, canary=stalls({9: (400.0, 7)})),
    case("late behind the robot's load", ROBOT, canary=stalls({13: (212.0, 7)}), robot_cpu=cpu({12: 45.0})),
    case("late behind the agent's", ROBOT, canary=stalls({13: (212.0, 7)}), agent_cpu=cpu({13: 45.0})),
    case("late behind the world's", ROBOT, row(13, stall=60.0), canary=stalls({13: (212.0, 7)})),
    case("late held to its own quota", ROBOT, canary=stalls({13: (212.0, 7)}, throttled=2)),
    case("a symptom beside a stall", ROBOT, SLOW, canary=stalls({13: (80.0, 2)}), void="host_stalled"),
    case("beside one in the ready line's second", ROBOT, row(11, loop=30), canary=stalls({10: (80.0, 2)}), void="loop_slow",
         why="with the host stalled: CPU 2's canary woke 80 ms late"),
    case("where the canary wrote nothing", ROBOT, SLOW, canary=stalls(missing=(13, 14)), void=gate.UNSEEN,
         why="stall canary wrote no line"),
    case("where it wrote the second before", ROBOT, SLOW, canary=stalls(missing=(14,)), scored=["loop_slow"]),
    case("where it never ran", ROBOT, SLOW, canary=[{"t": T0_WALL_S, "missing": "EPERM"}], void=gate.UNSEEN),
    case("no symptom and no canary", ROBOT, canary=[]),
    # a solver at its quota waits all the time: that must not hide a stall, nor pass for one
    *(case(f"a stall behind the load of {whose}", ROBOT, SLOW, canary=stalls(STALL, main="FIFO"), **{whose: BUSY},
           void="loop_slow", why="CPU 2's canary woke 80 ms late") for whose in ("agent_cpu", "robot_cpu")),
    *(case(f"the load alone, by a canary that says {said}", ROBOT, SLOW, canary=stalls(STALL, **said), agent_cpu=BUSY,
           scored=["loop_slow"])
      for said in ({}, {"main": "fair"}, {"main": "FIFO", "class": "fair"}, {"main": "FIFO", "throttled": 1})),
    case("a stall behind a load, with no symptom", ROBOT, canary=stalls(STALL, main="FIFO"), agent_cpu=BUSY),
]
MEMORY = [
    case("the machine's kill", ROBOT, robot_cpu=cpu(kills={14: (0, 1)}), void="memory_killed", at=3.6,
         why="killed 1 process(es) in the robot's container while it was under its own limit (it held 1.2 GiB of its 8 GiB)"),
    case("a kill at the container's limit", ROBOT, robot_cpu=cpu(kills={14: (1, 1)}, mem_gb=8.0)),
    case("a kill in the boot", ROBOT, robot_cpu=cpu(kills={5: (0, 1)})),
    case("the machine's kill before the death it made", ROBOT, exits=died(at=14.6), robot_cpu=cpu(kills={14: (0, 1)}),
         void="memory_killed", scored=["died"]),
    # the robot's container gone, by what the cgroup above it counted
    case("the container killed by the machine", NO_LOOP, said={"launcher_gone_s": 14.6}, robot_cpu=gone(0, 1),
         void="robot_gone", at=4.2, why="1 process(es) killed for memory and 0 limit(s) reached"),
    case("killed at its limit", NO_LOOP, said={"launcher_gone_s": 14.6}, robot_cpu=gone(1, 1)),
    case("killed at a limit reached a look before", NO_LOOP, said={"launcher_gone_s": 14.6}, robot_cpu=gone(0, 1, {14: (1, 0)})),
    case("ended by nobody knows whom", NO_LOOP, said={"launcher_gone_s": 14.6}, robot_cpu=gone(0, 0)),
    case("ended where no solver can", replace(NO_LOOP, login=None), said={"launcher_gone_s": 14.6}, robot_cpu=cpu(),
         void="robot_gone"),
    case("ended there with its computer full", replace(NO_LOOP, login=None), said={"launcher_gone_s": 14.6},
         robot_cpu=cpu(used=1.0)),
    case("ended before the episode's 0", NO_LOOP, said={"launcher_gone_s": 10.2}, void="robot_gone", at=0.0, why=gate.GAP),
]


@pytest.mark.parametrize("declared, rows, run, expected", [*WORLD, *GAPS, *SYMPTOMS, *WINDOWS, *DEATHS, *FLOODS, *CANARY, *MEMORY])
def test_what_the_world_saw_voids_a_run_or_counts_against_its_solver(declared, rows, run, expected) -> None:
    failure, why, at, scored = expected
    verdict = judged(declared, *rows, **run)
    void = verdict["void"] or {"failure": None, "why": "", "t_s": None}
    assert (void["failure"], [s["failure"] for s in verdict["scored"]]) == (failure, scored), verdict
    assert why in void["why"] and (at is None or void["t_s"] == pytest.approx(at)), verdict


@pytest.mark.parametrize("rows, exits, name", [
    ([SLOW], None, "loop_slow"), ([row(14, late=4)], None, "answer_missed"), ([], died(), "died"),
    ([], died("spawner", 14.5, 1), "died")])  # one that should end, but failed
def test_a_robots_symptom_is_the_solvers_only_with_a_login_and_a_healthy_host(rows, exits, name) -> None:
    ours = judged(ROBOT, *rows, exits=exits)
    assert ours["void"] is None and [s["failure"] for s in ours["scored"]] == [name], ours
    closed = judged(CLOSED, *rows, exits=exits)
    assert closed["void"]["failure"] == name and "no solver can log in" in closed["void"]["why"], closed
    starved = judged(ROBOT, *rows, row(13, stall=gate.STARVED_MS), exits=exits)
    assert starved["void"]["failure"] == name and "starved" in starved["void"]["why"] and not starved["scored"], starved


def test_a_scored_symptom_is_told_from_its_onset_without_the_seconds_the_host_starved() -> None:
    slow = judged(ROBOT, *(row(t, loop=30) for t in range(12, 20)), row(15, loop=30, stall=gate.STARVED_MS))["scored"][0]
    assert (slow["t_s"], slow["seconds"]) == (pytest.approx(1.6), 5)  # 12 to 18, the last being cut short, but 15 and 16


def test_a_loop_silent_after_a_scored_death_goes_with_it_and_one_silent_before_it_is_void() -> None:
    for onset in (14, 15):
        after = judged(REACHED, *(row(t, loop=0) for t in range(onset, 21)), exits=died(), seconds=22)
        (death,) = after["scored"]
        assert after["void"] is None and death["seconds"] == 1, after
        assert [(s["failure"], s["t_s"]) for s in death["then"]] == [("loop_slow", pytest.approx(onset - 10.4))], after
    before = judged(REACHED, *(row(t, loop=0) for t in range(13, 21)), exits=died(), seconds=22)
    assert before["void"]["failure"] == "loop_slow" and "no solver can log in" in before["void"]["why"], before
    starved = judged(REACHED, row(13, stall=gate.STARVED_MS), *(row(t, loop=0) for t in range(15, 21)), exits=died(), seconds=22)
    assert starved["void"]["failure"] == "died" and "starved" in starved["void"]["why"], starved


def test_a_slow_loop_into_the_death_of_the_program_that_drives_it_goes_with_the_death() -> None:
    """A program's loop falls before its exit is told, once the kernel has its core. With the robot's `loop_unit` named, a
    loop slow within the lookback goes with the death if the gate scores that, and is void otherwise."""
    for early, t_s in ((), 2.6), ((row(12, loop=20),), 1.6):
        with_it = judged(DRIVEN, *SILENT, *early, exits=died(at=15.4), seconds=22)
        (death,) = with_it["scored"]
        assert with_it["void"] is None and (death["failure"], death["t_s"]) == ("died", pytest.approx(4.6)), with_it
        assert [(s["failure"], s["t_s"]) for s in death["before"]] == [("loop_slow", pytest.approx(t_s))], with_it
    for changed, exits, why, scored in (
        ([row(14, loop=0, late=1, answer=26.0)], died(at=15.4), "no solver can log in", []),  # the world hurt it
        ([row(12, stall=gate.STARVED_MS)], died(at=15.4), "starved", ["died"]),
        ([], died("spawner", 15.4, 1), "no solver can log in", ["died"]),  # another program's death
        ([], died(at=17.4), "no solver can log in", ["died"]),  # past the lookback
        ([], None, "no solver can log in", []),
    ):
        void = judged(DRIVEN, *SILENT, *changed, exits=exits, seconds=22)
        assert void["void"]["failure"] == "loop_slow" and why in void["void"]["why"], (exits, void)
        assert [s["failure"] for s in void["scored"]] == scored and not any("before" in s for s in void["scored"]), void


@pytest.mark.parametrize("declared, reached, loop_hz", [
    (burger(), ("turtlebot3_node",), 50), (MICRODUCK, ("robotd", "configd", "mediad", "tofd", "updaterd"), 100)],
    ids=["turtlebot3", "microduck"])
def test_a_program_the_robots_solver_reaches_dies_at_its_cost_and_rtbs_own_at_none(declared, reached, loop_hz) -> None:
    quiet = [row(t, loop=loop_hz) for t in range(20)]
    for unit in reached:
        verdict = judged(declared, *quiet, exits=died(unit))
        assert verdict["void"] is None and [s["failure"] for s in verdict["scored"]] == ["died"], (unit, verdict)
    for unit in {u.name for u in (*declared.units, *declared.reference_units)} & {"feed", "relay"}:
        assert judged(declared, *quiet, exits=died(unit))["void"]["failure"] == "died", unit


def test_the_verdict_tells_the_worst_of_what_it_judged_and_nothing_of_the_boot() -> None:
    quiet = judged(ROBOT)
    assert quiet["void"] is None and quiet["scored"] == [] and quiet["judged_s"] == pytest.approx(9.6)
    assert quiet["worst"] == {"lag_ms": 2.0, "stall_ms": 1.0, "clock_step_ms": 0.01, "loop_hz": 50, "late_run": 0,
                              "host_wait_ns": None, "robot_wait_ms": None, "answer_ms": 1.0, "unread_ms": 5.0,
                              "canary_ms": None, "camera_ms": None}
    seen = judged(CLOSED, row(12, answer=20.0), host_wait=windows({12: 3000.0}), robot_cpu=cpu({12: 9.0}),
                  canary=stalls({12: (1.5, 3)}), said={"camera": {"hz": 5.0, "seconds": [[0, 5, 5, 240.0, 0]]}})
    assert seen["void"] is None and seen["canary"] == {"class": "FIFO", "lines": 21}, seen
    assert seen["worst"] == {**quiet["worst"], "answer_ms": 20.0, "host_wait_ns": 3000.0, "robot_wait_ms": 9.0,
                             "canary_ms": 1.5, "camera_ms": 240.0}
    killed = judged(ROBOT, robot_cpu=cpu(kills={14: (1, 1)}, mem_gb=8.0))["killed"]
    assert [(k["own_limit"], "at its own memory limit" in k["why"]) for k in killed] == [(True, True)], killed


@pytest.mark.parametrize("kills, own, void_at", [
    ({14: (1, 0), 15: (0, 1)}, [True], None),  # a look came between the two
    ({14: (2, 0), 15: (0, 1), 16: (0, 1)}, [True, True], None),
    ({13: (1, 1), 14: (1, 0), 15: (0, 1)}, [True, True], None),
    ({14: (1, 0), 15: (0, 1), 16: (0, 1)}, [True, False], 6.1),  # its limit answered for one
    ({14: (1, 1), 15: (0, 1)}, [True, False], 5.1),
    ({14: (1, 0), 17: (0, 1)}, [False], 7.1)])  # a limit reached, with no kill, long before
def test_each_limit_a_container_reached_answers_for_one_kill_soon_after(kills, own, void_at) -> None:
    """The kernel counts a limit reached before the kill it makes, so a look may fall between them. A kill no limit
    answers for is the machine's, in the robot's container and in the agent's."""
    samples = cpu(kills=kills)
    robots = judged(ROBOT, robot_cpu=samples)
    agents, at_limit = gate.memory_killed(samples, "the agent's", T0_WALL_S + READY_NS / 1e9)
    assert [kill["own_limit"] for kill in robots["killed"]] == own and len(at_limit) == sum(own), robots
    for void in (robots["void"], agents):
        assert (void or {}).get("failure") == (None if void_at is None else "memory_killed"), void
    assert void_at is None or agents["t_s"] == pytest.approx(void_at), agents


def test_a_void_runs_record_is_invalid_and_a_scored_symptom_is_noted_in_a_valid_one() -> None:
    def classified(*rows) -> tuple[dict, dict]:
        verdict, record = judged(ROBOT, *rows), {"problems": [], "notes": []}
        classify(record, {"plant": {"gate": verdict}, "client_connected": True}, "")
        return verdict, record

    verdict, record = classified(row(12, lag=80.0))
    assert not record["valid"] and record["problems"] == [f"void, world_late: {verdict['void']['why']}"], record
    _, record = classified(SLOW, row(15, loop=20))
    assert record["valid"] and any(n.startswith("loop_slow from 3.6 s, in 2 s") for n in record["notes"]), record
