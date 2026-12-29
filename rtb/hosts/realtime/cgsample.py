"""The sampler of a container's cgroup, for gate.py, run by the machine's keeper, where neither the robot nor the agent
can reach it. Each second it writes a line: the container's wait for a CPU, its use and throttling, its CPU limit, its
memory and its wait for memory, and the kernel's kills in it. What it can't read it says (`{"t", "missing": why}`), and
the gate voids what it then can't judge.

Whose a kill is: `memory.events` counts `oom_kill`, the processes killed, and `oom`, the times this cgroup's own limit
was reached. Its own limit raises both, `oom` first (measured: 0.2 to 1 ms before), so each `oom` is kept for the kill
that follows. The machine's killer raises `oom_kill` alone (mm/memcontrol.c; not reproduced here).

A container whose first process is killed is gone with its counters. The cgroup above it counts the same and stays, so
the last line is `"gone": {"oom", "oom_kill"}`, its rise since the last look, another container's in that second too.
"""

from __future__ import annotations

import glob
import json
import os
import select
import time

ROOT = "/sys/fs/cgroup"  # the host's cgroups, with `--cgroupns host`
LOOK_S = 1.0
KILL_LOOK_S = 0.05  # the least time between looks: a container held at its limit changes the file all the time
NO_KILL_S = 0.5  # an `oom` this old at a look that shows no kill has none: looks come each LOOK_S
FIND_S = 30.0  # how long to look for the cgroup: Docker makes it as the container starts
AGENT_CPU = "agent_cpu.jsonl"  # in the run's folder: the agent's container's samples


def find(container_id: str, root: str = ROOT) -> str | None:
    """The container's cgroup directory, by its full id, under either of Docker's drivers' layouts."""
    for pattern in (f"{root}/docker/{container_id}", f"{root}/system.slice/docker-{container_id}.scope",
                    f"{root}/*/docker-{container_id}.scope", f"{root}/**/{container_id}",
                    f"{root}/**/docker-{container_id}.scope"):
        for found in sorted(glob.glob(pattern, recursive=True)):
            if os.path.isfile(os.path.join(found, "cpu.stat")):
                return found
    return None


def read_cap(cgroup: str) -> str | None:
    """`cpu.max` as it reads. None: the kernel has taken the CPU controller away above it, so no limit holds."""
    try:
        with open(os.path.join(cgroup, "cpu.max"), encoding="ascii") as f:
            return f.read().strip()
    except FileNotFoundError:
        return None


def read_memory(cgroup: str) -> dict:
    """Its memory: bytes held, the limit as it reads, the cumulative wait, and its kills. What doesn't read is left
    out."""
    found: dict = {}
    for key, name, take in (("mem", "memory.current", lambda text: int(text)),
                            ("mem_max", "memory.max", lambda text: text.strip()),
                            ("mem_some_us", "memory.pressure", lambda text: int(text.split("\n")[0].rsplit("total=", 1)[1]))):
        try:
            with open(os.path.join(cgroup, name), encoding="ascii") as f:
                found[key] = take(f.read())
        except (OSError, ValueError, IndexError):
            pass
    found.update(read_kills(os.path.join(cgroup, "memory.events")))
    return found


def read_kills(events: str | int) -> dict:
    """`{"oom": n, "oom_kill": n}` from a `memory.events`, its path or an open descriptor; {} where it doesn't read."""
    try:
        if isinstance(events, int):
            text = os.pread(events, 4096, 0).decode("ascii")
        else:
            with open(events, encoding="ascii") as f:
                text = f.read()
        counts = dict(line.split() for line in text.splitlines() if line.strip())
        return {"oom": int(counts["oom"]), "oom_kill": int(counts["oom_kill"])}
    except (OSError, ValueError, KeyError):
        return {}


def read(cgroup: str) -> dict:
    """Its counters, in µs, cumulative, its cap and its memory. The cap comes first: a cgroup that has gone fails on the
    rest."""
    cap = read_cap(cgroup)
    with open(os.path.join(cgroup, "cpu.pressure"), encoding="ascii") as f:
        some = int(f.readline().rsplit("total=", 1)[1])
    with open(os.path.join(cgroup, "cpu.stat"), encoding="ascii") as f:
        stat = {k: int(v) for k, v in (line.split() for line in f if line.strip())}
    return {"some_us": some, "usage_us": stat["usage_usec"], "nr_throttled": stat.get("nr_throttled", 0),
            "throttled_us": stat.get("throttled_usec", 0), "cap": cap, **read_memory(cgroup)}


def sample(container_id: str, out: str, root: str = ROOT, looks: int | None = None) -> int:
    """A line in `out` each LOOK_S, and one at once at each kill, until the cgroup is gone. 1 when it was never
    found."""
    with open(out, "a", encoding="ascii") as f:
        def put(line: dict) -> None:
            f.write(json.dumps({"t": round(time.time(), 3), **line}) + "\n")
            f.flush()

        def gone() -> int:  # the container, with its cgroup
            after = read_kills(above)
            put({"gone": {k: after[k] - before[k] for k in after} if after and before else {}})
            return 0

        deadline, cgroup = time.monotonic() + FIND_S, None
        while (cgroup := find(container_id, root)) is None and time.monotonic() < deadline:
            time.sleep(0.2)
        if cgroup is None:
            put({"missing": f"no cgroup for {container_id[:12]} under {root}"})
            return 1
        events, poll = _watch_kills(cgroup)
        above, before = os.path.join(os.path.dirname(cgroup), "memory.events"), {}  # the cgroup above's, as last read
        try:
            last = read_kills(events).get("oom_kill") if events is not None else None
            due, n = time.monotonic(), 0
            while looks is None or n < looks:
                if not os.path.isdir(cgroup):
                    return gone()
                try:
                    now_above = read_kills(above)  # first: what ends the cgroup after it is in the rise
                    line = read(cgroup)
                    before = now_above
                    last = line.get("oom_kill", last)
                    put(line)
                except FileNotFoundError as e:
                    cap = read_cap(cgroup)  # before the look below, so that a None is a cgroup still there with no limit
                    if not os.path.isdir(cgroup):
                        return gone()
                    put({"missing": f"{type(e).__name__}: {e}", "cap": cap})  # still there: a kernel with no such file (`psi=0`)
                except (OSError, ValueError, IndexError, KeyError) as e:
                    put({"missing": f"{type(e).__name__}: {e}"})
                n += 1
                due += LOOK_S
                while (wait := due - time.monotonic()) > 0:
                    if poll is None or not _changed(poll, wait):
                        time.sleep(max(0.0, due - time.monotonic()))
                        break
                    now = read_kills(events).get("oom_kill")  # the kernel said the file changed
                    if now is not None and last is not None and now > last:
                        try:
                            put({**read(cgroup), "killed": now - last})
                        except (OSError, ValueError, IndexError, KeyError):  # going already: what the events file still says
                            put({**read_kills(events), "killed": now - last})
                    last = now if now is not None else last
                    time.sleep(min(KILL_LOOK_S, max(0.0, due - time.monotonic())))
            return 0
        finally:
            if events is not None:
                os.close(events)


def _watch_kills(cgroup: str) -> tuple[int | None, select.poll | None]:
    try:
        events = os.open(os.path.join(cgroup, "memory.events"), os.O_RDONLY)
    except OSError:
        return None, None
    poll = select.poll()
    poll.register(events, select.POLLPRI | select.POLLERR)
    return events, poll


def _changed(poll: select.poll, wait_s: float) -> bool:
    try:
        return bool(poll.poll(wait_s * 1000))
    except OSError:
        return False


def per_second(samples: list[dict], zero_s: float = 0.0) -> list[list]:
    """For each interval between two samples, `[its end in s after zero_s, CPUs used, ms held to its quota, ms waited
    for a CPU, MiB held, ms waited for memory]`, the last two None where unread. A `killed` line ends no interval."""
    read_ = [s for s in samples if "usage_us" in s and "killed" not in s]
    rows = []
    for a, b in zip(read_, read_[1:]):
        span = b["t"] - a["t"]
        if span <= 0:
            continue
        waited = None if "mem_some_us" not in a or "mem_some_us" not in b else round((b["mem_some_us"] - a["mem_some_us"]) / 1000, 1)
        rows.append([round(b["t"] - zero_s, 2), round((b["usage_us"] - a["usage_us"]) / 1e6 / span, 3),
                     round((b.get("throttled_us", 0) - a.get("throttled_us", 0)) / 1000, 1),
                     round((b["some_us"] - a["some_us"]) / 1000, 1),
                     None if "mem" not in b else round(b["mem"] / 2**20, 1), waited])
    return rows


def kills(samples: list[dict]) -> list[dict]:
    """The kernel's kills the samples show, `{"t", "killed", "own_limit", "mem", "mem_max"}`. With `own_limit` False,
    the machine's."""
    return _matched(samples)[0]


def _matched(samples: list[dict]) -> tuple[list[dict], int]:
    """`kills`' kills, and how many times the limit had been reached with no kill yet as the samples end."""
    found, before, hits, hit_t = [], None, 0, 0.0
    for s in samples:
        if "oom_kill" not in s:
            continue
        if before is not None:
            if (rose := s.get("oom", 0) - before.get("oom", 0)) > 0:
                hits, hit_t = hits + rose, s["t"]
            if (killed := s["oom_kill"] - before["oom_kill"]) > 0:
                found.append({"t": s["t"], "killed": killed, "own_limit": hits > 0,
                              "mem": s.get("mem", before.get("mem")),
                              "mem_max": s.get("mem_max", before.get("mem_max"))})
                hits = max(0, hits - killed)
            elif s["t"] - hit_t >= NO_KILL_S:
                hits = 0
        before = s
    return found, hits


def ending(samples: list[dict]) -> dict:
    """What the cgroup above the container's counted as it went, with the container's last unmatched `oom`; {} where it
    wasn't seen to go."""
    gone = next((s["gone"] for s in samples if "gone" in s), {})
    return {**gone, "oom": gone["oom"] + _matched(samples)[1]} if gone else {}
