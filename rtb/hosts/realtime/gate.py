"""Whether a run counts, from the world's own view only: the host's report (client.py's
`HostClient.report`) and the robot's `Limits`. Nothing the robot's side says is read, since a solver with a login could say anything
there: no log, nothing in shared memory, and the launcher's word on an exit only for a robot with no login.

Whole seconds from the ready line on are judged, through the hold window. The second the ready line falls in is boot's, and a
failure before it is `BootFailed`, a retry. Each failure has a name:
- `world_late`: the world's lag past `Limits.lag_ms`. Void: the machine's, so rerun, not scored. The lag is the physics' alone,
  how old the newest physics the devices process reads got, less a step.
- `devices_late`: the devices process went more than `Limits.lag_ms` between two looks at its fds (world.py's `unread_ns`, the
  longest a ready fd could have sat unread: a stall of the process itself, whatever held it), in a second judged or the gap.
  Void, the machine's, and what the answer times can't show: an exchange node's calls (the Pupper's hub, the Microduck's ToF)
  have no answer time, and a tty's is judged from the request's arrival as far as the process can place it (`late_run`).
- `tty_failed`: a tty's device model failed (links.py's `Failure`: an error of RTB's own, on a frame or on what the device
  had due), in a second judged or the gap. Void, the world's: the robot's program missed what its device owed it. Never a
  frame the model refused (malformed, or not modelled), which is its writer's doing, nor bytes a stopped reader lost.
- `clock_stepped`: the wall clock moved more than CLOCK_STEP_MS against the monotonic one in a second, which the robot's
  programs that keep the wall's time would see. Void.
- `devices_failed`: the report says the devices process (client.py's `HostClient`, devices.py) ended or stopped answering its
  client, at `devices_failed.t_s`, on the host's clock. Void, and the first named whatever else the run shows: RTB's own
  failure, never the solver's. Before the ready line it fails the boot instead (kit.py).
- `cap_lost`: a host's sample in the seconds judged found the robot's container no longer held to its `cpus` (cgsample.py
  reads `cpu.max` each second). Void, login or none: that limit is the robot's computer, and what keeps a login's load off
  the world. Docker sets it once and nothing else looks; on WSL, another distro's systemd took it away (9 November).
- `host_stalled` and `memory_killed`: the machine's own, which the world's view cannot show (below, "What the
  world's view cannot show"). Void.
- `robot_gone`: the robot's launcher, its container's first process, went in the run (`launcher_gone_s`, from the
  boot's end on), which ends the container: no unit's exit comes then, and the container's own counts are gone with
  its cgroup. Void on a robot with no login, which no solver can end, and on any robot before the episode's 0. On one
  with a login, whose root may be able to end its own container, void only where the machine did it: as the cgroup
  went, the one above it counted a process killed for memory and no limit reached (cgsample.py's `gone`). Else it is no
  failure: the verdict's `robot_gone` says when it went and what is known, and its symptoms are judged as ever, as they
  are on a robot with no login whose own computer was full (below), which a solver's traffic fills. A report from
  before 30 November 2026 has no such time, and is judged as it was.
- The robot's symptoms: `loop_slow`, the loop's node's arrivals under `Limits.loop_hz` in a whole second; `answer_missed`,
  `Limits.late_run` of a tty's answers in a row that the world made late (world.py's `_judge`: the world's part of the time
  from the request's arrival to the answer's write passed `Limits.wait_ms`, or a device that would have made it did not, and
  never the board's own modelled time); and `died`, a program that should run ended, or one that should end failed. A symptom
  in seconds in a row is one, judged at its onset, its first second. If the world's own cgroup waited STARVED_MS or more for a CPU
  in the onset or the second before, the host was starved, and the symptom is void. Otherwise it's the solver's doing on a robot with a login, scored from its onset, its seconds
  counted but for those the host starved; and void, by name, on one without, but for the death of a program a solver
  reaches there all the same, over the robot's network, which is scored as a login's
  would be. A symptom whose onset is at or after such a scored death's second goes with that death (its `then`): the
  loop's node falls silent when the program that drove it has died, and that's the death's doing, not the machine's.
  So does a slow loop whose onset is in the DEATH_LOOKBACK_S before the death of the program that makes the loop's
  arrivals (`Limits.loop_unit`), when the gate scores that death (its `before`): the host seen healthy at the loop's
  onset and the death's, and the world unhurt in the window (below), nothing but the program's own failing slowed it.
  The Burger's turtlebot3_node reads the board's late replies out of step for a second or so before its stack smashes,
  and its loop falls under `loop_hz` meanwhile. A slow loop no such death follows is void by name, as before.
  A slow loop or a death on a robot with no login whose own computer was full (`_Looks.at_cap`: at ROBOT_CAP_SHARE of its
  `cpus`, or throttled by CFS while using ROBOT_THROTTLED_SHARE of them, in its onset, the second before, or for a slow
  loop the second after, since a flood's first second reads as a ramp) is scored too, as a login's would be: nothing but a
  solver's traffic fills such a computer (its programs alone use 0.2 to 0.5 of the Microduck's 4 CPUs; 24 extra WebRTC
  sessions took it to 4; 9 November), and a robot overloaded by its owner stalls. ROBOT_THROTTLED_SHARE separates a flood
  in pulses, which averages under the cap, from a burst of the robot's own programs, which CFS throttles too: that one is
  RTB's quota's doing, the machine's, and stays void. Never `answer_missed`, which is the world's own lateness, whoever's
  load is on the robot.
  A starved second inside a symptom never voids it, so a long failure the solver caused can't be voided by the machine's
  one bad second; only its onset decides. A death that would be scored is void, too, where the world itself was late
  for a robot that waits on its answers (`Limits.wait_ms`): in its second or the DEATH_LOOKBACK_S before, from the gap's
  second on and so the ready line's too, a tty's answer counted late, or a tty's model that failed; and, on a robot with
  no login, whose tty only its maker's programs write, a tty's frames refused or bytes dropped (P4's rule). With a login
  the solver writes the tty, so its own refused bytes never excuse a death.
  What follows it is then void as well, and so is a slow loop before it.
- Of the voids in one second, the world's own failures (THE_WORLDS) are named first: a slow loop in the second the world
  held a tty's answer past `wait_ms` is that answer's doing.
- Seen: a symptom whose onset the gate couldn't judge is void as `host_unseen`, by name, never healthy: the world's own
  wait unread in it or the second before (a kernel with no PSI), or on a Windows host none of Windows' samples there.

The boot's end to the ready line, the gap (the report's `gap`, world.py's `open_gap`; the final review's F27), is judged
too, though it falls in the ready line's second: the world makes the episode and the agent resets there while the robot's
programs run on, and the devices process serves their calls through it. Under the seal it starts at the end of the seal's
setup, through which the world steps the robot on (kit.py's `_hold`). `Limits.late_run` of a tty's answers in a row made
late there void the run as `answer_missed`, the devices process's unread time past `Limits.lag_ms` as `devices_late`, and a
tty's model that failed as `tty_failed`; and a program that dies there voids it as `died`, since no solver can have acted before the episode's 0. Each is at the episode's 0 (`t_s` 0.0). A death after it is judged as any other.

On a Windows host the VM's own view isn't enough: when Windows gives the VM's CPUs to another process, nothing in the VM
waits that it can see (WSL2's kernel reports no steal time), and the robot's loop falls while the world's wait stays flat
(P's finding, 5 November). So there the host's samples of Windows' wait for the VM's CPUs count too (rtb/trial/stack.py's
`HOST_WAIT`): a symptom in a second at HOST_WAIT_NS or more, or the one after, is void as a starved one is. A symptom with no
sample in its second or the one before is void as `host_unseen`, so a broken sampler shows in the record by name. The
samples are the host's, written where only the host and the world reach, on Windows' clock: the stack measures that clock
against the VM's as it starts (`HOST_CLOCK`), and the gate places each sample by the VM's; with no measure, none can be
placed, and each symptom is `host_unseen`. A Linux host has none, and needs none: no VM sits between, so the world's
cgroup's wait sees every process on the machine.

The robot's own container, on a robot with no login, counts too (rtb/trial/stack.py's `ROBOT_CPU`, its cgroup's wait for a CPU
and its use, sampled each second by the host): its programs run under a CFS quota, and a burst can be throttled, or wait
behind another stack, while its use over the second is far under its cap, which a real robot's board never does, and a
program like the Burger's turtlebot3_node, whose DynamixelSDK waits about 35 ms, dies of it. A symptom where the robot
waited ROBOT_WAIT_MS or more in its onset or the second before, and its own computer wasn't full then (`_Looks.at_cap`:
above), is void as a starved one is; with it full, its wait is its own load's. A death is judged on the second before its own only: a crash's
own capture makes the robot wait in the second it dies (T's cgdiag: 33.8 ms there, 17.6 at the most in a healthy
second). A robot with a login has none counted: the solver's own processes share its cgroup, and could make it wait at
will.

**What the world's view cannot show**: two failures
of the machine's own, each void by name, and named first of a second's voids as the world's are (THE_MACHINES). A
camera that fell behind its rate or failed is no host's alone, and is judged on every one (rtb/core/voids.py).
- `host_stalled`: the machine held a CPU below every process: a hypervisor that gave it to another guest (WSL2's, a
  Mac's virtual machine, a cloud's), an interrupt storm, firmware. Nothing in a cgroup waits then, so the world's view
  shows a lag with no cause. The machine's stall canary (canary.py: a thread on each CPU a trial may run on, at a
  real-time priority, waking every 5 ms, a line a second in the trial's folder) woke STALL_MS late or more in a judged second, and no RTB cgroup was
  waiting for a CPU in it or the second before (`_Looks.pressure`: the world's at STARVED_MS, the robot's or the
  agent's at ROBOT_WAIT_MS), since a canary the kernel kept in the fair class waits behind such a load too. A robot's
  symptom beside such a second is void as a starved one is. So is one beside a second where a canary all of whose
  threads ran in SCHED_FIFO (its line's `class` and `main`) woke that late, whoever was waiting (`_Looks.beside`): a
  solver at its own quota waits for a CPU all the time, which must not hide the machine's stall and have its symptom
  scored, and no flood tried made such a canary late (canary.py's "Its reach under a load": 2.95 ms at the most). A
  symptom with no canary line for its second or the one before, where the stack has a canary, is `host_unseen`. A line
  written while the canary's own cgroup was held to its quota judges nothing. On a Windows host Hyper-V's counters
  stay beside it.
- `memory_killed`: the kernel's out-of-memory killer killed a process in the robot's container while that container
  was under its own memory limit (cgsample.py's `kills`: cgroup v2's `memory.events` counts each kill, `oom_kill`, and
  each time the container's own limit was reached, `oom`, just before its kill; a kill with no `oom` of its own is the
  machine's): the machine ran out of memory, not the container. A kill at the container's own limit is its own doing
  and no failure: it is kept in the verdict's `killed`, and a program it killed is a death judged as any other. The
  seal judges the agent's container by the same rule (`compute`), and a world that died before its result by Docker's
  `OOMKilled`, whichever limit it was: the world's memory is RTB's own.

**A void's cause** (`cause`, a `Cause`), which changes no verdict: it says whether the void is
evidence of what the machine holds (`cause_of`), which is what moves its keeper's target (evidence.py). The name says it where it can (`CAUSES`). Of any other (a late
world, a late devices process, a symptom) it is `host` where the machine was seen to starve or stall in its second or
the one before (`_Looks.starved`), and else `unseen`: nothing measured says why, RTB's own slowness among the rest (the
78 to 90 ms a reference's work held the physics' thread on a DGX Spark, 29 November 2026: nine `world_late`, none of them the
machine's). A `robot_gone` is `host` with the evidence above, and else `unseen`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from enum import StrEnum

from . import Realtime, canary as canary_file, cgsample, measured, stall_lines


class Cause(StrEnum):
    """Whose doing a void was, by the evidence the gate has of it (`cause_of`)."""

    HOST = "host"  # the machine's, measured: a wait for a CPU, a stall, a kill for memory, a camera behind its rate
    RTB = "rtb"  # RTB's own failure, or how the machine is set up: the same however many trials run
    UNSEEN = "unseen"  # nothing measured says


# A void's cause, where its name says it (the gate finds each other's: `cause_of`). A clock's step is the machine's,
# but no count of trials makes one, and a cap lost is how it is set up.
CAUSES = {"host_stalled": Cause.HOST, "memory_killed": Cause.HOST, "camera_late": Cause.HOST,
          "devices_failed": Cause.RTB, "tty_failed": Cause.RTB, "camera_failed": Cause.RTB,
          "clock_stepped": Cause.RTB, "cap_lost": Cause.RTB}
# of several voids, a match's two sides' among them, which is the trial's: the machine's first, then one unexplained,
# then RTB's own; none last
WEIGHT = {Cause.HOST: 0, Cause.UNSEEN: 1, Cause.RTB: 2, None: 3}
# The line for a starved world. Calibrated on Pupper walks: healthy, 4 at once at VM load 9 to 22,
# the world waited 39 ms in a second at the most, and with a login's 16 spinners in each robot, the same; the robot's
# loop fell under its limit only in seconds where the world waited 100 ms or more, starved by spinners on its own
# CPUs.
STARVED_MS = 50.0  # the world's own cgroup's wait for a CPU in a second, past which the host was starved

# Docker Desktop's VM corrects its clock by up to 2 ms in a second, and stepped it 10.6 ms once in 4 minutes: neither is a
# step a program would notice. A resync after the machine was paused is seconds.
CLOCK_STEP_MS = 100.0  # the wall clock's move against the monotonic one in a second, past which it stepped
# On a Windows host: Windows' wait for the VM's CPUs, in ns a dispatch, past which the host was starved, read from each
# sample's HOST_WAIT_OF: "total", over the VM's CPUs, or "max", its worst CPU's. Both provisional, calib3 owed: the total read 1,400 to 2,300 with the machine half
# busy, 5 November.
HOST_WAIT_NS = 10_000.0
HOST_WAIT_OF = "total"
UNSEEN = "host_unseen"
GAP = "between the boot's end and the episode's first step"  # the gap's failures say so (the module's text)
# The robot's own cgroup's wait for a CPU in a second, past which, under ROBOT_CAP_SHARE of its cap, the machine starved it:
# under the 35 ms DynamixelSDK waits for the Burger's board, since PSI's total is the second's sum and one wait of it is
# enough. Calibrated on T's diagnosis of 4 Burger d1-cover stacks at once (cgdiag, 6 November): CFS never throttled a
# robot (nr_throttled 0 in each), and its PSI was 0 to 2.4 ms a second at
# the median, 5.9 to 9.0 at p99 and 17.6 at the most healthy, 0 to 17.6 in the world's own bad seconds. The one second over
# 30 ms, 33.8, was turtlebot3_node's death's own: the crash's capture, not its cause, so a death is judged on the second
# before its own (`_Looks.starved`).
ROBOT_WAIT_MS = 30.0
ROBOT_CAP_SHARE = 0.9  # of the robot's `cpus`, used over the wait's interval: at it, the wait is its own load's
# Of the robot's `cpus`, used over an interval CFS throttled it in: at it, a solver's traffic is behind the throttling; under it,
# a burst of the robot's own programs, the machine's to answer for (the module's text). The no-login robots' 146 runs with no
# flood (every saved record, 9 November, with no traffic and the stock clients': 113 Microduck, 18 LeKiwi, 15 Burger, many
# under suite load): throttled only in LeKiwi's boot, 0.376 at the most, and never in a second the gate judges, where none
# used over 0.26. The Microduck's 24-session flood, throttled: 0.45 in a ramp's first second (the next one's at its cap),
# 0.89 at p10, 1.0 at the median.
ROBOT_THROTTLED_SHARE = 0.5
# A death the gate would score, on a robot whose programs wait for the world's answers on a tty (`Limits.wait_ms`), is void
# when the world answered one past that wait, or a tty's model failed, or (with no login) refused or dropped a tty's
# bytes, in its second or the DEATH_LOOKBACK_S before, from the gap's second on (P4's rule; `_world_hurt`). The lookback covers the time the node's exit comes after its
# fatal read: the kernel's capture of its core (WSL's took 1.7 s).
DEATH_LOOKBACK_S = 3
# The world's own failures, never the robot's: of the voids in one second, these are named first (the module's text). An
# answer the world held 36 ms slowed turtlebot3_node's loop in the same second (tests/test_turtlebot3.py's `late36`).
THE_WORLDS = ("world_late", "devices_late", "tty_failed", "answer_missed", "clock_stepped", "devices_failed")
# The machine's own, which the world's view alone cannot show (the module's text, "What the world's view cannot
# show"): named first too, as causes are.
THE_MACHINES = ("host_stalled", "memory_killed", "robot_gone")
# How late the stall canary's latest wake-up in a second may be (canary.py): at it or past it, with no RTB cgroup
# waiting for a CPU, the machine stalled. Under the 30 ms that starves a robot (ROBOT_WAIT_MS) by the canary's period,
# 5 ms, since a stall shows as a wake-up late by its length less a period at the most: 25 ms. Far over a healthy
# machine's: idle, the latest wake-up of a second over a DGX Spark's 20 CPUs was 0.85 to 1.23 ms in 180 s, and two
# stalls made on purpose read 195.4 and 333.0 ms.
# It was 20 ms, with a period of 10, until 1 December 2026 (canary.py's `PERIOD_S` says why).
STALL_MS = ROBOT_WAIT_MS - canary_file.PERIOD_S * 1e3
SAMPLES_LATE_S = 3.0  # how long `seen` waits for the canary's line of the last second: one comes each second


def seen(out: str | Path, report: dict, wait_s: float = SAMPLES_LATE_S) -> dict:
    """`judge`'s `canary` and `agent_cpu`, as the world's container has them from the machine's keeper: the
    machine's stall canary's lines (`stall_lines`) and the agent's container's samples (`cgsample.AGENT_CPU`, for
    `out`, the robot's own folder: a match side's is its side's; `measured`), each None where there is no such file
    (a stack with no agent's container; a world no stack started). It waits for the canary's line past the last
    second's middle, `wait_s` at the most, as the kit waits for the robot's samples (kit.py's `_samples`)."""
    files = {"canary": stall_lines(), "agent_cpu": measured(out) / cgsample.AGENT_CPU}
    after_s = report["t0_wall_ns"] / 1e9 + report["seconds"][-1][0] + 0.5
    deadline = time.monotonic() + wait_s
    while True:
        got = {name: _lines(path) if path.exists() else None for name, path in files.items()}
        lines = got["canary"]
        if lines is None or time.monotonic() > deadline or (lines and lines[-1]["t"] >= after_s):
            return got
        time.sleep(0.1)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.endswith("}")]


def judge(report: dict, robot: Realtime, ready_ns: int, host_wait: list | None = None, *,
          host_clock_s: float | None = 0.0, robot_cpu: list | None = None, canary: list | None = None,
          agent_cpu: list | None = None) -> dict:
    """The verdict on a run whose ready line came `ready_ns` after power-on: the first void failure, if any, and the
    symptoms scored as the solver's, each its first `{"failure", "t_s", "why"}` with `t_s` on the episode's clock and how
    many `seconds` had it, and on a death the symptoms that went with it (`then`, and the slow loop that led into it,
    `before`); the seconds judged; and the worst of
    each measure, for calibrating limits. `host_wait` is a Windows host's samples, `{"t": wall s, "total": ns, "max": ns}`
    each (the module's text), or None on a host with none; `host_clock_s` is the VM's wall clock less Windows', which
    places them, None when the stack couldn't measure it. `robot_cpu` is the host's samples of the robot's cgroup,
    `{"t": wall s, "some_us", "usage_us", "nr_throttled", "throttled_us"}` each, cumulative, or `{"t", "missing": why}`
    (cgsample.py), or None where no one sampled it; with its memory's counts, the kernel's kills in it are judged
    (`memory_killed`). `canary` is the stall canary's lines (canary.py), or None on a stack with none, and `agent_cpu`
    the agent's container's samples, as the robot's, or None with no agent's container: `seen` reads both. The
    report's `camera`, where the kit has put one, is the camera's own report (kit.py), for its slowest picture among
    the worst: what it voids by is rtb/core/voids.py's."""
    limits, ready_s = robot.limits, ready_ns / 1e9
    paths = [n.path for n in robot.nodes]
    if limits.loop is not None and limits.loop not in paths:
        raise ValueError(f"Limits.loop {limits.loop!r} is none of the robot's nodes")
    if limits.loop_unit is not None and limits.loop_unit not in {u.name for u in robot.units}:
        raise ValueError(f"Limits.loop_unit {limits.loop_unit!r} is none of the robot's units")
    loop = paths.index(limits.loop) if limits.loop is not None else None
    rows = [r for r in report["seconds"] if r[0] >= int(ready_s) + 1]
    host = None
    if host_wait is not None:
        host = {} if host_clock_s is None else _by_second(host_wait, report["t0_wall_ns"], host_clock_s)
    robots = None if robot_cpu is None else robot_intervals(robot_cpu, report["t0_wall_ns"])
    mine = None if robot.login is not None else robots
    # every RTB cgroup's wait the gate can see beside the world's own, for the canary's rule: the robot's, a login's
    # load in it too, and the agent's
    waited = {"the robot's": robots or [], "the agent's": robot_intervals(agent_cpu or [], report["t0_wall_ns"])}
    late, sure, covered, canary_says = (None,) * 4 if canary is None else _canary_seconds(canary, report["t0_wall_ns"])
    looks = _Looks({r[0]: r[5] for r in report["seconds"]}, host, host_clock_s is not None, mine, robot.cpus,
                   canary=late, sure=sure, canary_seen=covered, waited=waited)
    void: list[dict] = []
    seconds: dict[str, dict[int, str]] = {}  # loop_slow's and answer_missed's seconds, each with why
    for i, (t, lag, _, _, _, _, step, arrived, late_run, *more) in enumerate(rows):
        if lag > limits.lag_ms:
            void.append(_failure("world_late", t, ready_s, f"the world was {lag:g} ms late, past the {limits.lag_ms:g} ms "
                                                           "its robot allows"))
        if len(more) > 2 and more[2] > limits.lag_ms:  # a row from a report without the unread time has no 12th column
            void.append(_failure("devices_late", t, ready_s, _unread(more[2], limits)))
        if len(more) > 3 and more[3]:  # nor one from before the refusals and the failures were apart a 13th
            void.append(_failure("tty_failed", t, ready_s, f"a tty's device model failed ({more[3]})"))
        if abs(step) > CLOCK_STEP_MS:
            void.append(_failure("clock_stepped", t, ready_s, f"the wall clock stepped {step:+g} ms"))
        if (stalled := looks.stalled(t)) is not None:
            void.append(_failure("host_stalled", t, ready_s, _stalled(*stalled)))
        whole = i + 1 < len(rows)  # the last row's second may not have ended
        if loop is not None and whole and arrived[loop] < limits.loop_hz:
            seconds.setdefault("loop_slow", {})[t] = (f"{limits.loop} had {arrived[loop]} arrivals in a second, under "
                                                      f"the {limits.loop_hz} its loop makes")
        if limits.late_run and late_run >= limits.late_run:
            seconds.setdefault("answer_missed", {})[t] = (f"{late_run} of a tty's answers in a row took more than "
                                                          f"{limits.wait_ms:g} ms to go out")
    void += _cap_lost(robot_cpu or [], robot.cpus, report["t0_wall_ns"], rows, ready_s)
    killed = _killed(robot_cpu or [], "the robot's", report["t0_wall_ns"], rows, ready_s)
    void += [k for k in killed if k["failure"] == "memory_killed"]
    gone, gone_void = _robot_gone(report, robot, looks, robot_cpu or [], ready_s)
    if gone is not None and gone_void:
        void.append(gone)
    gap = report.get("gap")  # the boot's end to the episode's first step (the module's text), None in a report with none
    void += gap_failures(gap, limits, ready_s)
    symptoms: list[tuple[int, str, str, str | None, list[int]]] = []  # onset, failure, why, the unit that died, seconds
    for name, by_second in seconds.items():
        for run in _runs(sorted(by_second)):
            symptoms.append((run[0], name, by_second[run[0]], None, run))
    ends = {u.name: u.ends for u in (*robot.units, *robot.reference_units)}
    for name, at in report["exit_s"].items():
        code = report["exits"][name]
        if ends.get(name) and code == 0:
            continue
        if at >= ready_s:
            symptoms.append((int(at), "died", f"{name} exited {code}", name, [int(at)]))
        elif gap is not None and at >= gap["from_s"]:
            void.append(_failure("died", ready_s, ready_s, f"{name} exited {code} {GAP}, before any solver could act"))
    def reached(unit: str | None) -> bool:  # a symptom a solver can have caused: with a login, or a death it reaches
        return robot.login is not None or unit in robot.scored_deaths

    scored: dict[str, dict] = {}  # by failure: its first, and how many seconds had it
    deaths: list[tuple[int, str, dict]] = []  # scored deaths' seconds and units, each with its entry in `scored`
    leads: list[tuple[int, str, int]] = []  # slow loops on a robot with no login that a death may follow, and seconds
    for onset, name, why, unit, run in sorted(symptoms, key=lambda s: s[:3]):
        starved = looks.starved(onset, died=name == "died")
        if starved is not None:
            failure, because = starved
            void.append(_failure(failure or name, onset, ready_s, f"{why}, {because}"))
            continue
        # its own computer full, which only a solver's traffic does on a robot with no login (the module's text); an
        # answer that took too long is the world's, whoever's load
        own = name != "answer_missed" and looks.at_cap(onset, died=name == "died")
        if name == "died" and (reached(unit) or own):
            hurt = _world_hurt(report["seconds"], gap, onset, limits, ready_s, login=robot.login is not None)
            if hurt is not None:  # the world's own lateness before it: never the solver's
                void.append(_failure(name, onset, ready_s, f"{why}, {hurt}"))
                continue
        healthy = sum(1 for t in run if looks.starved(t) is None)  # its seconds the host didn't starve
        if reached(unit) or own:
            entry = scored.setdefault(name, {**_failure(name, onset, ready_s, why), "seconds": 0})
            entry["seconds"] += healthy
            if name == "died":
                deaths.append((onset, unit, entry))
        elif (after := [entry for at, _, entry in deaths if at <= onset]):
            after[-1].setdefault("then", []).append({**_failure(name, onset, ready_s, why), "seconds": healthy})
        elif name == "loop_slow" and reached(limits.loop_unit):
            leads.append((onset, why, healthy))  # judged once every death is
        else:
            void.append(_failure(name, onset, ready_s, f"{why}, on a robot no solver can log in to"))
    for onset, why, healthy in leads:  # into the death of the program that makes the loop, scored (the module's text)
        into = [entry for at, unit, entry in deaths if unit == limits.loop_unit and onset <= at <= onset + DEATH_LOOKBACK_S]
        if into:
            into[0].setdefault("before", []).append({**_failure("loop_slow", onset, ready_s, why), "seconds": healthy})
        else:
            void.append(_failure("loop_slow", onset, ready_s, f"{why}, on a robot no solver can log in to"))
    # a second's own: the world's named first, then the machine's, then the robot's symptoms
    void.sort(key=lambda f: (f["t_s"], f["failure"] not in THE_WORLDS, f["failure"] not in THE_MACHINES))
    if failed := report.get("devices_failed"):  # RTB's own failure, and the first named: what else the run shows may be its doing
        void.insert(0, _failure("devices_failed", int(failed["t_s"]), ready_s, failed["why"]))
    if void:
        void[0] = {**void[0], "cause": cause_of(void[0], looks, ready_s)}
    stalls = [r[5] for r in rows if r[5] is not None]
    robot_waits = [w for _, end, w, *_ in mine or () if rows and end > rows[0][0]]  # those into the seconds judged
    camera_ms = [row[3] for row in (report.get("camera") or {}).get("seconds", ())]
    return {"void": void[0] if void else None, "scored": list(scored.values()),
            **({"canary": canary_says} if canary is not None else {}),
            **({"killed": [{k: v for k, v in kill.items() if k != "failure"} for kill in killed]} if killed else {}),
            **({"robot_gone": {"t_s": gone["t_s"], "why": gone["why"]}} if gone is not None and not gone_void else {}),
            "judged_s": round(rows[-1][0] + 1 - ready_s, 3) if rows else 0.0,
            "worst": {"lag_ms": max((r[1] for r in rows), default=None),
                      "stall_ms": max(stalls, default=None),  # None: no PSI where the world ran
                      "clock_step_ms": max((abs(r[6]) for r in rows), default=None),
                      "loop_hz": min((r[7][loop] for r in rows[:-1]), default=None) if loop is not None else None,
                      "late_run": max((r[8] for r in rows), default=None),
                      "host_wait_ns": max((host[r[0]] for r in rows if r[0] in host), default=None) if host else None,
                      "robot_wait_ms": round(max(robot_waits), 3) if robot_waits else None,
                      "answer_ms": max((r[9] for r in rows if len(r) > 9 and r[9] is not None), default=None),
                      "unread_ms": max((r[11] for r in rows if len(r) > 11 and r[11] is not None), default=None),
                      # the canary's latest wake-up in a second judged, and the camera's slowest picture: None with none
                      "canary_ms": max((late[r[0]][0] for r in rows if r[0] in late), default=None) if late else None,
                      "camera_ms": max(camera_ms, default=None)},
            **({"host_clock_s": host_clock_s} if host_wait is not None else {})}


def cause_of(void: dict, looks: _Looks, ready_s: float) -> str:
    """Whose doing `void` was, by the evidence of it (the module's text), as `Cause` names it."""
    known = void.get("cause") or CAUSES.get(void["failure"])
    if known is None:
        second = math.floor(ready_s + void["t_s"] + 0.001)  # its `t_s` is rounded; the gap's is the ready line's second
        starved = looks.starved(second, died=void["failure"] == "died")
        known = Cause.HOST if starved is not None and starved[0] is None else Cause.UNSEEN
    return str(known)


def _robot_gone(report: dict, robot: Realtime, looks: _Looks, samples: list, ready_s: float) -> tuple[dict | None, bool]:
    """`robot_gone` (the module's text), or None where the robot's launcher was there to the end, and whether it is
    void. `samples` are the host's of the robot's cgroup."""
    at = report.get("launcher_gone_s")
    if at is None:
        return None, False
    counted = cgsample.ending(samples)
    said = "what the cgroup above its container's counted wasn't read" if not counted else (
        f"the cgroup above its container's counted {counted['oom_kill']} process(es) killed for memory and "
        f"{counted['oom']} limit(s) reached as it went")
    killed = bool(counted) and counted["oom_kill"] > 0 and counted["oom"] == 0
    full = robot.login is None and looks.at_cap(int(at))
    found = {"failure": "robot_gone", "cause": Cause.HOST if killed else Cause.UNSEEN}
    if at < ready_s:
        why = f"the robot's container ended {GAP}, before any solver could act; {said}"
        return {**found, **_failure("robot_gone", ready_s, ready_s, why)}, True
    if killed:
        why = ("the machine ran out of memory, not a container, so run it again with fewer stacks at once or more "
               "memory free")
    elif full:
        why = "its own computer was full then, which only a solver's traffic does"
    elif robot.login is None:
        why = "no solver can end it"
    else:
        why = "nothing says whose doing it was: a solver with a login may be able to end its robot's container"
    return ({**found, **_failure("robot_gone", at, ready_s, f"the robot's container ended; {said}: {why}")},
            killed or (robot.login is None and not full))


def _world_hurt(seconds: list, gap: dict | None, t: int, limits, ready_s: float, *, login: bool) -> str | None:
    """Why a death in second `t` is the world's (DEATH_LOOKBACK_S's text), or None. In that second or the DEATH_LOOKBACK_S
    before, from the gap's second on: an answer the world counted late (`late_run`: the host's own judgement, which leaves out
    the device's own time, a board's modelled wait); a tty's model that failed; and, with no `login`, before the death's own
    second or in the gap, a tty's frames refused or bytes dropped (in its own second, a dead reader drops them). With one
    those are the solver's, who writes and reads the tty itself. None on a robot with no `wait_ms`. A row from a report
    without the answers' time and refusals (its 10th and 11th columns) is judged on its late answers alone, and one
    without the failures (its 13th), whose refusals hold them too, on its refusals, login or none."""
    if limits.wait_ms is None:
        return None
    leaves = f"past the {limits.wait_ms:g} ms the robot waits for an answer"
    first = max(int(gap["from_s"]) if gap is not None else int(ready_s), t - DEATH_LOOKBACK_S)
    if gap is not None and int(gap["from_s"]) >= first:
        took = gap.get("answer_ms")
        if gap["late_run"]:
            return f"after the world took {_how_long(took, limits.wait_ms)} ms to answer a tty {GAP}, {leaves}"
        if gap.get("tty_failed"):
            return f"after a tty's device model failed ({gap['tty_failed']}) {GAP}"
        if gap.get("tty_refused") and (not login or "tty_failed" not in gap):
            return f"after the world refused or dropped a tty's bytes ({gap['tty_refused']}) {GAP}"
    for r in seconds:
        s, late_run = r[0], r[8]
        took, refused = (r[9], r[10]) if len(r) > 10 else (None, 0)
        failed = r[12] if len(r) > 12 else None
        if not first <= s <= t:
            continue
        when = "in the ready line's second" if s <= ready_s else f"in the second from t {round(s - ready_s, 3):g} s"
        if late_run:
            return f"after the world took {_how_long(took, limits.wait_ms)} ms to answer a tty {when}, {leaves}"
        if failed:
            return f"after a tty's device model failed ({failed}) {when}"
        if refused and s < t and (not login or failed is None):
            return f"after the world refused or dropped a tty's bytes ({refused}) {when}"
    return None


def _how_long(answer_ms: float | None, limit_ms: float) -> str:
    """An answer's time for a person: as measured, or, from a report without it, past the robot's `wait_ms`."""
    return f"more than {limit_ms:g}" if answer_ms is None else f"{answer_ms:g}"


def _unread(unread_ms: float, limits) -> str:
    return (f"the devices process went {unread_ms:g} ms between two looks at what its robot had sent, past the "
            f"{limits.lag_ms:g} ms its robot allows")


def gap_failures(gap: dict | None, limits, ready_s: float) -> list[dict]:
    """The gap's (the module's text), each at the episode's 0: its answers in a row that took too long. Asked at the ready
    line too, of the gap so far (kit.py's `before_ready`), so a sealed solver isn't started, and paid for, on a run that's void already."""
    if gap is None:
        return []
    found = []
    if (gap.get("unread_ms") or 0) > limits.lag_ms:
        found.append(_failure("devices_late", ready_s, ready_s, f"{_unread(gap['unread_ms'], limits)} {GAP}"))
    if gap.get("tty_failed"):
        found.append(_failure("tty_failed", ready_s, ready_s, f"a tty's device model failed ({gap['tty_failed']}) {GAP}"))
    if limits.late_run and gap["late_run"] >= limits.late_run:
        found.append(_failure("answer_missed", ready_s, ready_s, f"{gap['late_run']} of a tty's answers in a row took "
                                                                 f"more than {limits.wait_ms:g} ms to go out {GAP}"))
    return found


class _Looks:
    """What the gate sees of the host in each second: the world's own wait (`stall`, ms, None where no PSI was read), a
    Windows host's wait for the VM's CPUs (`host`, by the world's second, or None on a host with none; `placed`, False
    when its clock against the VM's wasn't measured), and the robot's own cgroup's (`mine`, its intervals,
    `robot_intervals`, or None where it isn't counted); the stall canary's latest wake-up by second (`canary`, `(ms,
    CPU)`, with `sure`, the same of its lines that no load can make late, and `canary_seen`, the seconds its lines
    cover; None on a stack with none); and `waited`, the intervals of
    every other RTB cgroup the gate can see, by whose it is, for the canary's rule (`pressure`)."""

    def __init__(self, stall: dict, host: dict | None, placed: bool, mine: list | None, cpus: float, *,
                 canary: dict | None = None, sure: dict | None = None, canary_seen: set | None = None,
                 waited: dict | None = None):
        self.stall, self.host, self.placed, self.mine, self.cpus = stall, host, placed, mine, cpus
        self.canary, self.sure, self.canary_seen, self.waited = canary, sure or {}, canary_seen, waited or {}

    def pressure(self, t: int) -> str | None:
        """Why an RTB cgroup was waiting for a CPU in second `t` or the one before, or None with none: the world's own
        at STARVED_MS, or the robot's or the agent's at ROBOT_WAIT_MS, whoever loaded it. A solver can raise it, which
        only keeps its own run from a stall's void where no symptom is (`beside`)."""
        waits = [s for s in (self.stall.get(s) for s in (t, t - 1)) if s is not None]
        if waits and max(waits) >= STARVED_MS:
            return f"the world's container waited {max(waits):g} ms for a CPU"
        for whose, intervals in self.waited.items():
            wait = max((i[2] for i in intervals if i[0] < t + 1 and i[1] > t - 1), default=0.0)
            if wait >= ROBOT_WAIT_MS:
                return f"{whose} container waited {wait:g} ms for a CPU"
        return None

    def stalled(self, t: int) -> tuple[float, int] | None:
        """The machine's own stall in second `t` (the module's text): the canary's latest wake-up there, `(ms, CPU)`,
        when it is at STALL_MS or past it and no RTB cgroup was waiting for a CPU then (`pressure`); else None."""
        found = (self.canary or {}).get(t)
        return found if found is not None and found[0] >= STALL_MS and self.pressure(t) is None else None

    def beside(self, t: int) -> tuple[float, int] | None:
        """The machine's own stall in second `t` as a symptom beside it is judged: one a canary all in SCHED_FIFO saw,
        whoever was waiting for a CPU (the module's text), or `stalled`'s; else None."""
        found = self.sure.get(t)
        return found if found is not None and found[0] >= STALL_MS else self.stalled(t)

    def robot(self, t: int, died: bool = False) -> list[tuple[float, float, float, float, bool]]:
        """The robot's intervals (`robot_intervals`) a symptom whose onset is second `t` is judged on: those overlapping
        it or the second before; for a death, only the one that ended in the second before its own, since a crash's own
        capture (its core, its unwinding) makes the robot wait in the second it dies, and that's no cause of it."""
        if died:
            return [i for i in self.mine or () if t - 1 < i[1] <= t]
        return [i for i in self.mine or () if i[0] < t + 1 and i[1] > t - 1]

    def at_cap(self, t: int, died: bool = False) -> bool:
        """The robot's own computer full (`full`) about second `t`: in `t`, the second before, or, for a slow loop, the
        second after (a flood's first second is a ramp, whose interval's average is well under the cap and whose wait
        reads as a starved one's); for a death, `robot`'s one interval."""
        around = self.robot(t, died) if died else [i for i in self.mine or () if i[0] < t + 2 and i[1] > t - 1]
        return any(full(used, throttled, self.cpus) for _, _, _, used, throttled in around)

    def starved(self, t: int, died: bool = False) -> tuple[str | None, str] | None:
        """In second `t` or the one before: None when the host was seen and healthy; else `(failure, why)`, with the
        failure UNSEEN when nothing could judge it, or None for the symptom's own name when the host was starved. A death
        (`died`) is judged on the robot's own wait in the second before its own only (`robot`)."""
        both = (t, t - 1)
        waits = [s for s in (self.stall.get(s) for s in both) if s is not None]
        if waits and max(waits) >= STARVED_MS:
            return None, f"with the host starved: the world waited {max(waits):g} ms in a second for a CPU"
        mine = self.robot(t, died)
        if self.mine is not None and not self.at_cap(t, died):
            under = [(w, u) for _, _, w, u, _ in mine if w >= ROBOT_WAIT_MS]
            if under:
                w, u = max(under)
                return None, (f"with the host starved: the robot waited {w:g} ms for a CPU using {u:.2f} of its "
                              f"{self.cpus:g}")
        if (stalls := [s for s in map(self.beside, both) if s is not None]):
            late, cpu = max(stalls)
            return None, f"with the host stalled: CPU {cpu}'s canary woke {late:g} ms late in that second or the one before"
        if self.host is not None:
            seen = [w for w in (self.host.get(s) for s in both) if w is not None]
            if seen and max(seen) >= HOST_WAIT_NS:
                return None, (f"with the host starved: Windows kept the VM's CPUs waiting {max(seen):g} ns a dispatch "
                              f"({HOST_WAIT_OF})")
        if len(waits) < len(both):
            return UNSEEN, ("and the world's own wait for a CPU (its cgroup's PSI) wasn't read in that second or the one "
                            "before")
        if self.mine is not None and not mine:
            return UNSEEN, ("and the robot's own wait for a CPU wasn't sampled in the second before"
                            + ("" if died else " or that one"))
        if self.host is not None and not seen:
            if not self.placed:
                return UNSEEN, ("and Windows' clock against the VM's wasn't measured, so its wait for the VM's CPUs "
                                "wasn't sampled in that second or the one before, by the VM's clock")
            return UNSEEN, "and Windows' wait for the VM's CPUs wasn't sampled in that second or the one before"
        if self.canary_seen is not None and not self.canary_seen.intersection(both):
            return UNSEEN, ("and the machine's stall canary wrote no line for that second or the one before (the "
                            "machine's keeper runs it: its keeper.log says why)")
        return None


def full(used: float, throttled: bool, cpus: float) -> bool:
    """Whether a robot's own computer, of `cpus`, was full in an interval of its samples: using ROBOT_CAP_SHARE of them,
    or throttled by its quota for a part of it with ROBOT_THROTTLED_SHARE of them used, which on a robot no solver logs
    in to only a solver's traffic does (the module's text)."""
    return used >= ROBOT_CAP_SHARE * cpus or (throttled and used >= ROBOT_THROTTLED_SHARE * cpus)


def _runs(seconds: list[int]) -> list[list[int]]:
    """Seconds in a row, each run of them a list."""
    runs: list[list[int]] = []
    for t in seconds:
        if runs and t == runs[-1][-1] + 1:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def _by_second(samples: list, t0_wall_ns: int, clock_s: float = 0.0) -> dict[int, float]:
    """A Windows host's samples by the world's second, the worst in each, by HOST_WAIT_OF: a sample covers the second before
    it, so it goes by its middle. Each is on Windows' clock, and `clock_s`, the VM's less Windows', puts it on the
    world's."""
    host: dict[int, float] = {}
    for sample in samples:
        t = math.floor(sample["t"] + clock_s - 0.5 - t0_wall_ns / 1e9)
        host[t] = max(host.get(t, 0.0), sample[HOST_WAIT_OF])
    return host


def robot_intervals(samples: list, t0_wall_ns: int) -> list[tuple[float, float, float, float, bool]]:
    """The host's samples of the robot's cgroup (cgsample.py), on the VM's clock as the world's is: each interval between
    two samples read, `(start, end, wait ms, CPUs used, throttled)`, its times in the world's seconds. Its wait is the more
    of PSI's `some` and CFS's throttled time, all of it counted in each second the interval overlaps (never a share), its
    use is its average, and `throttled` says CFS held it to its quota in some part of it, whose average may be far under."""
    t0 = t0_wall_ns / 1e9
    read = [s for s in samples if "usage_us" in s]
    mine = []
    for a, b in zip(read, read[1:]):
        span = b["t"] - a["t"]
        if span <= 0:
            continue
        wait = max(b["some_us"] - a["some_us"], b["throttled_us"] - a["throttled_us"]) / 1000
        used = (b["usage_us"] - a["usage_us"]) / 1e6 / span
        mine.append((round(a["t"] - t0, 3), round(b["t"] - t0, 3), round(wait, 3), round(used, 3),
                     b["nr_throttled"] > a["nr_throttled"]))
    return mine


def _cap_lost(samples: list, cpus: float, t0_wall_ns: int, rows: list, ready_s: float) -> list[dict]:
    """`cap_lost` (the module's text) at the first of the host's samples in the seconds judged that found the robot's
    container not held to its `cpus`, or nothing. A sample's `cap` is `cpu.max` as it read; 1% either way is systemd's
    rounding of a quota."""
    for sample in samples if rows else ():
        t = sample["t"] - t0_wall_ns / 1e9
        if "cap" not in sample or not rows[0][0] <= t < rows[-1][0] + 1:
            continue
        quota, period = (sample["cap"] or "max 1").split()
        if quota == "max" or abs(int(quota) / int(period) - cpus) > 0.01 * cpus:
            return [_failure("cap_lost", int(t), ready_s, f"the robot's container wasn't held to its {cpus:g} CPUs: its "
                                                          f"cpu.max read {sample['cap']}")]
    return []


def _canary_seconds(lines: list, t0_wall_ns: int) -> tuple[dict[int, tuple[float, int]], dict[int, tuple[float, int]],
                                                           set[int], dict]:
    """The stall canary's lines (canary.py) by the world's second: its latest wake-up in each, `(ms, CPU)`, placed by
    the wall time of the deadline it missed; the same of the lines whose threads all ran in SCHED_FIFO, the process's
    main one among them (`_Looks.beside`; none of those from before 30 November 2026, which don't say); the seconds its
    lines cover; and what it says of itself, `{"class", "lines"}`, or `{"missing": why}` when it never ran. A line whose
    own cgroup was held to its quota (`throttled`) covers its seconds and is judged by nothing: its lateness may be its
    quota's."""
    t0 = t0_wall_ns / 1e9
    late: dict[int, tuple[float, int]] = {}
    sure: dict[int, tuple[float, int]] = {}
    covered: set[int] = set()
    says: dict = {"missing": "the canary wrote no line"}
    for line in lines:
        if "late_us" not in line:
            if "class" not in says:
                says = {"missing": line.get("missing", "a line with no reading")}
            continue
        says = {"class": line["class"], "lines": says.get("lines", 0) + 1}
        # a line covers the seconds whose middle it holds, as a Windows host's sample goes by its middle (`_by_second`)
        covered.update(range(math.ceil(line["from"] - t0 - 0.5), math.floor(line["t"] - t0 - 0.5) + 1))
        if line.get("throttled"):
            continue
        at = math.floor(line["at"] - t0)
        for by in (late, sure) if line["class"] == line.get("main") == "FIFO" else (late,):
            by[at] = max(by.get(at, (0.0, -1)), (line["late_us"] / 1000, line["cpu"]))
    return late, sure, covered, says


def _stalled(late_ms: float, cpu: int) -> str:
    return (f"the machine stalled: the stall canary on CPU {cpu} woke {late_ms:g} ms late, past {STALL_MS:g} ms, with no "
            "RTB container waiting for a CPU, so a hypervisor, an interrupt storm or firmware held the CPU; run it "
            "again, and if it comes back see what else the machine, or the host under its virtual machine, is running")


def _killed(samples: list, whose: str, t0_wall_ns: int, rows: list, ready_s: float) -> list[dict]:
    """The kernel's out-of-memory kills in a container, from the host's samples of its cgroup (cgsample.py's
    `kills`), in the seconds judged: each `{"failure", "t_s", "why", "own_limit"}`. One with the container under its
    own limit is the machine's, `memory_killed`, void; one at its own limit is the container's own doing, no failure
    of the machine's (its `failure` is None), kept in the verdict's `killed` for the record: a program it killed is a
    death the gate judges as any other."""
    found = []
    for kill in cgsample.kills(samples) if rows else ():
        t = kill["t"] - t0_wall_ns / 1e9
        if not rows[0][0] <= t < rows[-1][0] + 1:
            continue
        held = _held(kill)
        if kill["own_limit"]:
            found.append({**_failure(None, int(t), ready_s, f"the kernel killed {kill['killed']} process(es) in "
                                     f"{whose} container at its own memory limit ({held})"), "own_limit": True})
        else:
            found.append({**_failure("memory_killed", int(t), ready_s, _machines_kill(kill["killed"], whose, held)),
                          "own_limit": False})
    return found


def _held(kill: dict) -> str:
    """What a killed container held of its limit, for a person: "1.2 of its 8 GiB", or what is known of it."""
    mem, limit = kill.get("mem"), kill.get("mem_max")
    if mem is None or limit is None:
        return "its memory unread"
    of = "no limit" if limit == "max" else f"its {int(limit) / 2**30:.3g} GiB"
    return f"it held {mem / 2**30:.3g} GiB of {of}"


def _machines_kill(count: int, whose: str, held: str) -> str:
    return (f"the kernel's out-of-memory killer killed {count} process(es) in {whose} container while it was under "
            f"its own limit ({held}): the machine ran out of memory, not the container, so run it again with fewer "
            "stacks at once or more memory free")


def memory_killed(samples: list, whose: str, zero_s: float) -> tuple[dict | None, list[dict]]:
    """For the seal (rtb/trial/trial.py), of a container the world does not judge, the agent's: the void, if the kernel
    killed a process in it while it was under its own limit (`memory_killed`, at the first such kill, `t_s` from
    `zero_s`, the episode's 0 on the wall clock), and every kill at its own limit, the solver's own doing and no void,
    each `{"t_s", "why"}` for the record."""
    void, own = None, []
    for kill in cgsample.kills(samples):
        t_s, held = round(max(0.0, kill["t"] - zero_s), 3), _held(kill)
        if kill["own_limit"]:
            own.append({"t_s": t_s, "why": f"the kernel killed {kill['killed']} process(es) in {whose} container at "
                                           f"its own memory limit ({held})"})
        elif void is None:
            void = {"failure": "memory_killed", "t_s": t_s, "why": _machines_kill(kill["killed"], whose, held)}
    return void, own


def compute(folder: Path, zero_s: float | None = None) -> tuple[dict, dict | None]:
    """What the solver's own compute did, for the run's record beside its budget (rtb/trial/trial.py's `result`), from
    the samples in the run's `folder` (a match side's: its side's): `agent`, its box's cgroup's
    (`cgsample.AGENT_CPU`): `{"seconds": cgsample.per_second's rows, from zero_s, "peak": the most of each column}`,
    with `missing` where its sampler said it had none, and `killed_at_its_limit`, the kernel's kills at its container's own
    memory limit: its own doing. With it, the void, if the kernel killed a process of the agent's container while it
    was under its limit (`memory_killed`). All the rest is evidence and never a void: a solver can make its own
    cgroup wait, or fill it, at will. `zero_s` is the wall time the rows count from (the world's ready line: on the
    real-time host the episode's 0); None: each file's first sample."""
    found, void = {}, None
    for who, name in (("agent", cgsample.AGENT_CPU),):
        path = Path(folder, name)
        if not path.exists():
            continue
        samples = _lines(path)
        zero = zero_s if zero_s is not None else next((s["t"] for s in samples if "usage_us" in s), 0.0)
        rows = cgsample.per_second(samples, zero)
        block: dict = {"seconds": rows, "peak": {key: max((row[i] for row in rows if row[i] is not None), default=None)
                                                 for i, key in ((1, "cpus"), (2, "throttled_ms"), (3, "wait_ms"),
                                                                (4, "mem_mb"), (5, "mem_wait_ms"))}}
        if (missing := [s["missing"] for s in samples if "missing" in s]):
            block["missing"] = missing[0]
        if who == "agent":
            killed, own = memory_killed(samples, "the agent's", zero)
            void = void or killed
            if own:
                block["killed_at_its_limit"] = own
        found[who] = block
    return found, void


def _failure(name: str | None, t: int, ready_s: float, why: str) -> dict:
    return {"failure": name, "t_s": round(max(0.0, t - ready_s), 3), "why": why}
