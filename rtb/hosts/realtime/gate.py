"""Whether a run counts, from the world's own view only: the host's report and the robot's `Limits`. Nothing the robot's
side says is read, since a solver with a login could say anything there. Judged are the whole seconds after the ready
line's own, through the hold window, and the gap before it (`gap_failures`).

Always void: the world, its devices process or a tty's model late or failed, a clock that stepped, the robot's CPU limit
lost, the machine stalled or out of memory, or the robot's container gone and not by a solver.

A symptom (`loop_slow`, `answer_missed`, `died`) is judged by its onset, the first of its seconds in a row, so one bad
second of the machine can't void a long failure the solver caused:
1. Void, if the host was starved in the onset or the second before, or nothing could tell (`_Looks.starved`).
2. Void, a death that would be scored, if the world hurt the program first (`_world_hurt`).
3. Scored, where a solver can cause it: with a login any symptom; without, the death of a program in
   `Realtime.scored_deaths`, or a slow loop or a death while the robot's own computer was full (`_Looks.at_cap`).
4. Part of a scored death at or before it, or, a slow loop, of the death soon after of the program that drives it.
5. Void otherwise.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from enum import StrEnum

from . import Realtime, canary as canary_file, cgsample, measured, stall_lines


class Cause(StrEnum):
    """Whose doing a void was. It changes no verdict: only the machine's voids move its keeper's target."""

    HOST = "host"  # the machine's, measured: a wait for a CPU, a stall, a kill for memory, a camera behind its rate
    RTB = "rtb"  # RTB's own failure, or how the machine is set up: the same however many trials run
    UNSEEN = "unseen"  # nothing measured says; RTB's own slowness may be behind it


# by a void's name. A clock's step is the machine's, but no count of trials makes one
CAUSES = {"host_stalled": Cause.HOST, "memory_killed": Cause.HOST, "camera_late": Cause.HOST,
          "devices_failed": Cause.RTB, "tty_failed": Cause.RTB, "camera_failed": Cause.RTB,
          "clock_stepped": Cause.RTB, "cap_lost": Cause.RTB}
# of several voids, the trial's cause is the one with the least
WEIGHT = {Cause.HOST: 0, Cause.UNSEEN: 1, Cause.RTB: 2, None: 3}
# The world's wait for a CPU in a second, past which the host was starved. Measured: 39 at most on a healthy host, 100
# or more wherever a starved robot's loop fell under its limit.
STARVED_MS = 50.0

# The wall clock's move against the monotonic one in a second. Docker Desktop's VM moves its by up to 11 ms (measured).
CLOCK_STEP_MS = 100.0
# A Windows host's wait for the VM's CPUs past which it was starved, ns a dispatch (assumed). Measured half busy: 1,400
# to 2,300.
HOST_WAIT_NS = 10_000.0
UNSEEN = "host_unseen"
GAP = "between the boot's end and the episode's first step"
# The robot's wait for a CPU in a second past which the machine starved it: under the 35 ms DynamixelSDK waits for the
# Burger's board. Measured: 17.6 at most on a healthy host.
ROBOT_WAIT_MS = 30.0
ROBOT_CAP_SHARE = 0.9  # of the robot's `cpus`, used over the wait's interval: at it, the wait is its own load's
# The share of its CPUs, used in an interval CFS throttled, from which a solver's traffic is behind the throttling.
# Under it, it is a burst of the robot's own programs, and so RTB's quota's doing. Measured: 0.26 at most with no flood,
# 0.45 or more in one.
ROBOT_THROTTLED_SHARE = 0.5
# The seconds before a death in which the world may have caused it: its exit comes after its core's capture (measured:
# 1.7 s).
DEATH_LOOKBACK_S = 3
# Of the voids in one second these are named first, as causes: an answer the world held slows the robot's loop too
THE_WORLDS = ("world_late", "devices_late", "tty_failed", "answer_missed", "clock_stepped", "devices_failed")
# named next: the world's view can't show them
THE_MACHINES = ("host_stalled", "memory_killed", "robot_gone")
# How late the stall canary may wake: it shows a stall's length less at most one period. Measured: 1.23 at most when
# idle.
STALL_MS = ROBOT_WAIT_MS - canary_file.PERIOD_S * 1e3
SAMPLES_LATE_S = 3.0  # how long `seen` waits for the canary's line of the last second: one comes each second


def seen(out: str | Path, report: dict, wait_s: float = SAMPLES_LATE_S) -> dict:
    """`judge`'s `canary` and `agent_cpu`, from the machine's keeper's files in the robot's folder `out`, each None
    where there is no file. It waits up to `wait_s` for the last second's lines."""
    canary = lines_to_the_end(report, stall_lines(), time.monotonic() + wait_s)
    return {"canary": canary, "agent_cpu": _lines(measured(out) / cgsample.AGENT_CPU)}


def lines_to_the_end(report: dict, path: Path, deadline: float, clock_s: float = 0.0) -> list[dict] | None:
    """The samples in a file that grows by a line a second, once one is past the middle of the run's last second or
    `deadline` has come; None with no file. `clock_s`: how far their clock is behind this one's."""
    after_s = report["t0_wall_ns"] / 1e9 + report["seconds"][-1]["t"] + 0.5
    while (lines := _lines(path)) is not None and not (lines and lines[-1]["t"] + clock_s >= after_s) and time.monotonic() <= deadline:
        time.sleep(0.1)
    return lines


def _lines(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.endswith("}")]


def judge(report: dict, robot: Realtime, ready_ns: int, host_wait: list | None = None, *,
          host_clock_s: float | None = 0.0, robot_cpu: list | None = None, canary: list | None = None,
          agent_cpu: list | None = None) -> dict:
    """The verdict: the first void, the symptoms scored as the solver's (`t_s` on the episode's clock), the seconds
    judged and the worst of each measure.

    `host_wait`: a Windows host's samples, `{"t": wall s, "total": ns, "max": ns}`; None on any other. `host_clock_s`:
    the VM's wall clock less Windows', None if unmeasured. `robot_cpu`, `agent_cpu`: cgsample.py's samples. `canary`:
    canary.py's lines."""
    limits, ready_s = robot.limits, ready_ns / 1e9
    paths = [n.path for n in robot.nodes]
    if limits.loop is not None and limits.loop not in paths:
        raise ValueError(f"Limits.loop {limits.loop!r} is none of the robot's nodes")
    if limits.loop_unit is not None and limits.loop_unit not in {u.name for u in robot.units}:
        raise ValueError(f"Limits.loop_unit {limits.loop_unit!r} is none of the robot's units")
    loop = paths.index(limits.loop) if limits.loop is not None else None
    rows = [r for r in report["seconds"] if r["t"] >= int(ready_s) + 1]
    host = None
    if host_wait is not None:
        host = {} if host_clock_s is None else _by_second(host_wait, report["t0_wall_ns"], host_clock_s)
    robots = None if robot_cpu is None else robot_intervals(robot_cpu, report["t0_wall_ns"])
    mine = None if robot.login is not None else robots
    waited = {"the robot's": robots or [], "the agent's": robot_intervals(agent_cpu or [], report["t0_wall_ns"])}
    late, sure, covered, canary_says = (None,) * 4 if canary is None else _canary_seconds(canary, report["t0_wall_ns"])
    looks = _Looks({r["t"]: r["stall_ms"] for r in report["seconds"]}, host, host_clock_s is not None, mine, robot.cpus,
                   canary=late, sure=sure, canary_seen=covered, waited=waited)
    void: list[dict] = []
    seconds: dict[str, dict[int, str]] = {}  # loop_slow's and answer_missed's seconds, each with why
    for i, row in enumerate(rows):
        t, lag, step, late_run = row["t"], row["lag_ms"], row["clock_step_ms"], row["late_run"]
        if lag > limits.lag_ms:
            void.append(_failure("world_late", t, ready_s, f"the world was {lag:g} ms late, past the {limits.lag_ms:g} ms "
                                                           "its robot allows"))
        if row["unread_ms"] > limits.lag_ms:
            void.append(_failure("devices_late", t, ready_s, _unread(row["unread_ms"], limits)))
        if row["tty_failed"]:
            void.append(_failure("tty_failed", t, ready_s, f"a tty's device model failed ({row['tty_failed']})"))
        if abs(step) > CLOCK_STEP_MS:
            void.append(_failure("clock_stepped", t, ready_s, f"the wall clock stepped {step:+g} ms"))
        if (stalled := looks.stalled(t)) is not None:
            void.append(_failure("host_stalled", t, ready_s, _stalled(*stalled)))
        whole = i + 1 < len(rows)  # the last row's second may not have ended
        if loop is not None and whole and row["arrived"][loop] < limits.loop_hz:
            seconds.setdefault("loop_slow", {})[t] = (f"{limits.loop} had {row['arrived'][loop]} arrivals in a second, "
                                                      f"under the {limits.loop_hz} its loop makes")
        if limits.late_run and late_run >= limits.late_run:
            seconds.setdefault("answer_missed", {})[t] = (f"{late_run} of a tty's answers in a row took more than "
                                                          f"{limits.wait_ms:g} ms to go out")
    void += _cap_lost(robot_cpu or [], robot.cpus, report["t0_wall_ns"], rows, ready_s)
    killed = _killed(robot_cpu or [], "the robot's", report["t0_wall_ns"], rows, ready_s)
    void += [k for k in killed if k["failure"] == "memory_killed"]
    gone, gone_void = _robot_gone(report, robot, looks, robot_cpu or [], ready_s)
    if gone is not None and gone_void:
        void.append(gone)
    gap = report.get("gap")  # None where the devices process failed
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
        # a solver's traffic may have filled the robot's computer; a late answer is the world's, whoever's load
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
    for onset, why, healthy in leads:
        into = [entry for at, unit, entry in deaths if unit == limits.loop_unit and onset <= at <= onset + DEATH_LOOKBACK_S]
        if into:
            into[0].setdefault("before", []).append({**_failure("loop_slow", onset, ready_s, why), "seconds": healthy})
        else:
            void.append(_failure("loop_slow", onset, ready_s, f"{why}, on a robot no solver can log in to"))
    void.sort(key=lambda f: (f["t_s"], f["failure"] not in THE_WORLDS, f["failure"] not in THE_MACHINES))
    if failed := report.get("devices_failed"):  # RTB's own failure, and the first named: what else the run shows may be its doing
        void.insert(0, _failure("devices_failed", int(failed["t_s"]), ready_s, failed["why"]))
    if void:
        void[0] = {**void[0], "cause": cause_of(void[0], looks, ready_s)}
    stalls = [r["stall_ms"] for r in rows if r["stall_ms"] is not None]
    robot_waits = [w for _, end, w, *_ in mine or () if rows and end > rows[0]["t"]]  # those into the seconds judged
    camera_ms = [row[3] for row in (report.get("camera") or {}).get("seconds", ())]
    return {"void": void[0] if void else None, "scored": list(scored.values()),
            **({"canary": canary_says} if canary is not None else {}),
            **({"killed": [{k: v for k, v in kill.items() if k != "failure"} for kill in killed]} if killed else {}),
            **({"robot_gone": {"t_s": gone["t_s"], "why": gone["why"]}} if gone is not None and not gone_void else {}),
            "judged_s": round(rows[-1]["t"] + 1 - ready_s, 3) if rows else 0.0,
            "worst": {"lag_ms": max((r["lag_ms"] for r in rows), default=None),
                      "stall_ms": max(stalls, default=None),  # None: no PSI where the world ran
                      "clock_step_ms": max((abs(r["clock_step_ms"]) for r in rows), default=None),
                      "loop_hz": min((r["arrived"][loop] for r in rows[:-1]), default=None) if loop is not None else None,
                      "late_run": max((r["late_run"] for r in rows), default=None),
                      "host_wait_ns": max((host[r["t"]] for r in rows if r["t"] in host), default=None) if host else None,
                      "robot_wait_ms": round(max(robot_waits), 3) if robot_waits else None,
                      "answer_ms": max((r["answer_ms"] for r in rows), default=None),
                      "unread_ms": max((r["unread_ms"] for r in rows), default=None),
                      "canary_ms": max((late[r["t"]][0] for r in rows if r["t"] in late), default=None) if late else None,
                      "camera_ms": max(camera_ms, default=None)},
            **({"host_clock_s": host_clock_s} if host_wait is not None else {})}


def cause_of(void: dict, looks: _Looks, ready_s: float) -> str:
    """Whose doing `void` was: as its name says, or the machine's if it was seen to starve or stall then."""
    known = void.get("cause") or CAUSES.get(void["failure"])
    if known is None:
        second = math.floor(ready_s + void["t_s"] + 0.001)  # its `t_s` is rounded; the gap's is the ready line's second
        starved = looks.starved(second, died=void["failure"] == "died")
        known = Cause.HOST if starved is not None and starved[0] is None else Cause.UNSEEN
    return str(known)


def _robot_gone(report: dict, robot: Realtime, looks: _Looks, samples: list, ready_s: float) -> tuple[dict | None, bool]:
    """`robot_gone`, or None where the robot's launcher was there to the end, and whether it is void: before the
    episode's 0; where the machine ran out of memory; and with no login, unless a solver's traffic had filled its
    computer."""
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
    """Why a death in second `t` is the world's, or None: in that second or the DEATH_LOOKBACK_S before, a tty's answer
    late or its model failed, or, with no `login`, a tty's frames refused or bytes dropped. A dead reader drops bytes in
    the death's own second, so that one is not asked, and with a login the solver writes the tty."""
    if limits.wait_ms is None:
        return None
    since = max(int(gap["from_s"]) if gap is not None else int(ready_s), t - DEATH_LOOKBACK_S)
    counted = [(GAP, gap)] if gap is not None and int(gap["from_s"]) >= since else []
    for row in seconds:
        if since <= row["t"] <= t:
            in_boot = row["t"] <= ready_s
            counted.append(("in the ready line's second" if in_boot else
                            f"in the second from t {round(row['t'] - ready_s, 3):g} s", row))
    for when, counts in counted:
        if counts["late_run"]:
            return (f"after the world took {counts['answer_ms']:g} ms to answer a tty {when}, past the "
                    f"{limits.wait_ms:g} ms the robot waits for an answer")
        if counts["tty_failed"]:
            return f"after a tty's device model failed ({counts['tty_failed']}) {when}"
        if counts["tty_refused"] and not login and counts.get("t") != t:
            return f"after the world refused or dropped a tty's bytes ({counts['tty_refused']}) {when}"
    return None


def _unread(unread_ms: float, limits) -> str:
    return (f"the devices process went {unread_ms:g} ms between two looks at what its robot had sent, past the "
            f"{limits.lag_ms:g} ms its robot allows")


def gap_failures(gap: dict | None, limits, ready_s: float) -> list[dict]:
    """What voids a run between the boot's end and the episode's 0, where no solver can have acted. The ready line asks
    it too, so that no solver is started, and paid for, on a run already void."""
    if gap is None:
        return []
    found = []
    if gap["unread_ms"] > limits.lag_ms:
        found.append(_failure("devices_late", ready_s, ready_s, f"{_unread(gap['unread_ms'], limits)} {GAP}"))
    if gap["tty_failed"]:
        found.append(_failure("tty_failed", ready_s, ready_s, f"a tty's device model failed ({gap['tty_failed']}) {GAP}"))
    if limits.late_run and gap["late_run"] >= limits.late_run:
        found.append(_failure("answer_missed", ready_s, ready_s, f"{gap['late_run']} of a tty's answers in a row took "
                                                                 f"more than {limits.wait_ms:g} ms to go out {GAP}"))
    return found


class _Looks:
    """What the gate sees of the host, by the world's second. `stall`: the world's wait for a CPU, ms, None unread.
    `host`: a Windows host's, None on any other; `placed`: its clock was measured. `mine`: the robot's
    `robot_intervals`, None with a login, since the solver could make it wait at will. `canary`: its latest wake-up,
    `(ms, CPU)`; `sure`: from the lines no load can make late; `canary_seen`: the seconds covered. `waited`: every other
    RTB cgroup's intervals."""

    def __init__(self, stall: dict, host: dict | None, placed: bool, mine: list | None, cpus: float, *,
                 canary: dict | None = None, sure: dict | None = None, canary_seen: set | None = None,
                 waited: dict | None = None):
        self.stall, self.host, self.placed, self.mine, self.cpus = stall, host, placed, mine, cpus
        self.canary, self.sure, self.canary_seen, self.waited = canary, sure or {}, canary_seen, waited or {}

    def pressure(self, t: int) -> str | None:
        """Why an RTB cgroup was waiting for a CPU in second `t` or the one before, or None."""
        waits = [s for s in (self.stall.get(s) for s in (t, t - 1)) if s is not None]
        if waits and max(waits) >= STARVED_MS:
            return f"the world's container waited {max(waits):g} ms for a CPU"
        for whose, intervals in self.waited.items():
            wait = max((i[2] for i in intervals if i[0] < t + 1 and i[1] > t - 1), default=0.0)
            if wait >= ROBOT_WAIT_MS:
                return f"{whose} container waited {wait:g} ms for a CPU"
        return None

    def stalled(self, t: int) -> tuple[float, int] | None:
        """The machine's own stall in second `t`: the canary STALL_MS late or more with no RTB cgroup waiting, since a
        canary in the fair class waits behind such a load too."""
        found = (self.canary or {}).get(t)
        return found if found is not None and found[0] >= STALL_MS and self.pressure(t) is None else None

    def beside(self, t: int) -> tuple[float, int] | None:
        """The machine's stall in second `t`, beside a symptom. A canary all in SCHED_FIFO counts whoever was waiting:
        no load makes it late (measured: 2.95 ms at most), and a solver at its quota must not hide the stall."""
        found = self.sure.get(t)
        return found if found is not None and found[0] >= STALL_MS else self.stalled(t)

    def robot(self, t: int, died: bool = False) -> list[tuple[float, float, float, float, bool]]:
        """The robot's intervals that overlap second `t` or the one before. For a death, only the one that ended before
        `t`: the capture of its core makes the robot wait too."""
        if died:
            return [i for i in self.mine or () if t - 1 < i[1] <= t]
        return [i for i in self.mine or () if i[0] < t + 1 and i[1] > t - 1]

    def at_cap(self, t: int, died: bool = False) -> bool:
        """The robot's own computer full about second `t`. For a slow loop that takes in the second after: a flood's
        first second averages under the cap."""
        around = self.robot(t, died) if died else [i for i in self.mine or () if i[0] < t + 2 and i[1] > t - 1]
        return any(full(used, throttled, self.cpus) for _, _, _, used, throttled in around)

    def starved(self, t: int, died: bool = False) -> tuple[str | None, str] | None:
        """None if the host was seen healthy in second `t` and the one before; else `(failure, why)`, the failure UNSEEN
        when nothing could judge it and None when the host was starved."""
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
                return None, (f"with the host starved: Windows kept the VM's CPUs waiting {max(seen):g} ns a dispatch")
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
    """Whether a robot's own computer, of `cpus`, was full in an interval. With no login only a solver's traffic fills
    it."""
    return used >= ROBOT_CAP_SHARE * cpus or (throttled and used >= ROBOT_THROTTLED_SHARE * cpus)


def _runs(seconds: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for t in seconds:
        if runs and t == runs[-1][-1] + 1:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def _by_second(samples: list, t0_wall_ns: int, clock_s: float = 0.0) -> dict[int, float]:
    """A Windows host's worst sample in each of the world's seconds. A sample covers the second before it, so it goes by
    its middle."""
    host: dict[int, float] = {}
    for sample in samples:
        t = math.floor(sample["t"] + clock_s - 0.5 - t0_wall_ns / 1e9)
        host[t] = max(host.get(t, 0.0), sample["total"])
    return host


def robot_intervals(samples: list, t0_wall_ns: int) -> list[tuple[float, float, float, float, bool]]:
    """The intervals between a cgroup's samples, `(start, end, wait ms, CPUs used, throttled)`, in the world's seconds.
    The wait is the more of PSI's `some` and CFS's throttled time."""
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
    """The first judged sample whose `cpu.max` isn't the robot's `cpus`, within systemd's rounding of a quota (1%)."""
    for sample in samples if rows else ():
        t = sample["t"] - t0_wall_ns / 1e9
        if "cap" not in sample or not rows[0]["t"] <= t < rows[-1]["t"] + 1:
            continue
        quota, period = (sample["cap"] or "max 1").split()
        if quota == "max" or abs(int(quota) / int(period) - cpus) > 0.01 * cpus:
            return [_failure("cap_lost", int(t), ready_s, f"the robot's container wasn't held to its {cpus:g} CPUs: its "
                                                          f"cpu.max read {sample['cap']}")]
    return []


def _canary_seconds(lines: list, t0_wall_ns: int) -> tuple[dict[int, tuple[float, int]], dict[int, tuple[float, int]],
                                                           set[int], dict]:
    """The stall canary's lines by the world's second: its latest wake-up in each, placed by the deadline it missed; the
    same from the lines whose threads all ran in SCHED_FIFO; the seconds covered; and what it ran as. A line written
    while its own cgroup was throttled judges nothing."""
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
        # a line covers the seconds whose middle it holds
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
    """The kernel's out-of-memory kills in a container in the seconds judged. One under the container's own limit is the
    machine's and void. One at the limit is the container's own doing and only recorded."""
    found = []
    for kill in cgsample.kills(samples) if rows else ():
        t = kill["t"] - t0_wall_ns / 1e9
        if not rows[0]["t"] <= t < rows[-1]["t"] + 1:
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
    """The same for the agent's container: the void, if any, and every kill at its own limit. `zero_s`: the episode's 0
    on the wall clock."""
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
    """What the solver's compute did, for the record, from its container's samples: rows from `zero_s` (wall time; None:
    the first sample), each column's peak, and the kills at its own limit; and the void, if the machine ran out of
    memory. The rest never voids: a solver can make its own cgroup wait at will."""
    path = Path(folder, cgsample.AGENT_CPU)
    if not path.exists():
        return {}, None
    samples = _lines(path)
    zero = zero_s if zero_s is not None else next((s["t"] for s in samples if "usage_us" in s), 0.0)
    rows = cgsample.per_second(samples, zero)
    columns = ((1, "cpus"), (2, "throttled_ms"), (3, "wait_ms"), (4, "mem_mb"), (5, "mem_wait_ms"))
    agent: dict = {"seconds": rows, "peak": {key: max((row[i] for row in rows if row[i] is not None), default=None)
                                             for i, key in columns}}
    if (missing := [s["missing"] for s in samples if "missing" in s]):
        agent["missing"] = missing[0]
    void, own = memory_killed(samples, "the agent's", zero)
    if own:
        agent["killed_at_its_limit"] = own
    return {"agent": agent}, void


def _failure(name: str | None, t: int, ready_s: float, why: str) -> dict:
    return {"failure": name, "t_s": round(max(0.0, t - ready_s), 3), "why": why}
