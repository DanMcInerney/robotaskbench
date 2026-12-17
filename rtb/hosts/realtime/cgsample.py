"""The host's sampler of a container's cgroup: each second, the
container's wait for a CPU (`cpu.pressure`'s `some` total), its use and throttling (`cpu.stat`), cumulative, its CPU
limit as it stands (`cpu.max`), and its memory: what it holds (`memory.current`) against its limit (`memory.max`), its
wait for memory (`memory.pressure`'s `some` total) and the kernel's kills in it (`memory.events`), as a line of its file
in the stack's out. A stack samples its robot's container (`ROBOT_CPU`), and the seal its agent's (`AGENT_CPU`). The
gate takes each interval's differences: a symptom where the robot waited while it used under its cap is the machine's,
a run whose robot lost its cap is void, and so is one where the kernel killed a process in a container that was under
its own limit (`memory_killed`). The agent's samples are evidence in the run's record beside the solver's budget
(`per_second`), and never a void but for such a kill: a solver can raise pressure in its own cgroup at will. A run's
file is the host's alone: this runs in a container of the stack's own (rtb/trial/stack.py), with the host's cgroups and no
network, and neither the robot nor the agent can reach it.

**A kill, and whose.** `memory.events` counts `oom_kill`, the processes of this cgroup killed by any out-of-memory
killer, and `oom`, the times this cgroup's own limit was reached with nothing left to reclaim. A kill at the
container's own limit raises both. The machine's own killer, or a limit above the
container (Docker Desktop's VM's), raises `oom_kill` alone: the kernel counts `oom` on the cgroup whose limit was hit,
and upwards from it, never downwards (mm/memcontrol.c; no such kill was induced here, since it takes the machine out
of memory). So a kill with no `oom` of its own is the machine's kill of a container under its own limit. The kernel
raises `oom` first and `oom_kill` once it has chosen a process and killed it (0.2 ms later, and 1 ms with 200 idle
processes to choose from, at kills made on a DGX Spark, 30 November 2026), so a look may fall between the two, and each
`oom` is kept for the kill that follows it (`kills`): one `oom` answers for one kill, and one that no kill has followed
by the first look NO_KILL_S or more after it had none. The kernel says when the file changes, so the sampler reads it
then, at once, and writes a line of its own (`"killed": n`; 0.17 s ahead of the next look in that run); it then looks
no oftener than every KILL_LOOK_S, so a container held at its limit, whose `max` count changes all the time, costs the
sampler little. A container whose first process is the one killed is gone, its cgroup and counters with it, before any
reader gets there (the same run's second container): of that kill there is Docker's own word (`OOMKilled`,
rtb/hosts/docker_cli.py's `state`), which says that it was killed and not under whose limit, and what the cgroup above
counted, since the kernel counts both upwards and that one stays. The sampler reads it at each look, and once the
container's has gone its last line is `"gone": {"oom", "oom_kill"}`, each count's rise there since its last look at
the container (`ending`; {} where it can't be read). A kill with no limit reached is the machine's, as above. Another
container's under the same cgroup shows there too: a kill at its own limit in that same second hides the machine's,
and the machine's kill of another in the second this one ends for a reason of its own reads as this one's. Seen on
a DGX Spark (30 November 2026): each of three containers whose first process passed its own 64 MiB limit left `{"oom": 1,
"oom_kill": 1}`, and one that `docker kill` ended left 0 and 0. The machine's own kill of a container's first process
was not made, so its 0 and 1 is the kernel's rule and not a measurement.

The standard library only, run by the world's image's Python as a file (`python3 -I cgsample.py ID OUT [--canary
OUT]`), so it imports nothing of RTB. It finds the cgroup by its container's id under Docker's two drivers' layouts
(cgroupfs's `docker/<id>`, systemd's `system.slice/docker-<id>.scope`), and ends once the cgroup is gone, the
container with it. A cgroup it can't find, or a file it can't read, it says so in the file (`{"t", "missing": why}`),
and the gate voids the symptoms it can't judge as `host_unseen`. With `--canary`, it starts the stall canary as its
child, for the stack's life (canary.py: one a stack, in this container for its real-time priority limit).
"""

from __future__ import annotations

import glob
import json
import os
import select
import subprocess
import sys
import time

ROOT = "/sys/fs/cgroup"  # the host's cgroups, with `--cgroupns host`
LOOK_S = 1.0
KILL_LOOK_S = 0.05  # after a look at `memory.events` the kernel asked for, the least time to the next
NO_KILL_S = 0.5  # an `oom` this old at a look that shows no kill has none (the module's text): looks come each LOOK_S
FIND_S = 30.0  # how long to look for the cgroup: Docker makes it as the container starts
AGENT_CPU = "agent_cpu.jsonl"  # in the run's folder: the agent's container's samples (rtb/trial/trial.py)


def find(container_id: str, root: str = ROOT) -> str | None:
    """The container's cgroup directory, by its full id, or None."""
    for pattern in (f"{root}/docker/{container_id}", f"{root}/system.slice/docker-{container_id}.scope",
                    f"{root}/*/docker-{container_id}.scope", f"{root}/**/{container_id}",
                    f"{root}/**/docker-{container_id}.scope"):
        for found in sorted(glob.glob(pattern, recursive=True)):
            if os.path.isfile(os.path.join(found, "cpu.stat")):
                return found
    return None


def read_cap(cgroup: str) -> str | None:
    """`cpu.max` as it reads, None with no such file: the kernel has taken the CPU controller away above this cgroup, so no
    limit holds."""
    try:
        with open(os.path.join(cgroup, "cpu.max"), encoding="ascii") as f:
            return f.read().strip()
    except FileNotFoundError:
        return None


def read_memory(cgroup: str) -> dict:
    """The cgroup's memory (the module's text): `mem`, bytes held; `mem_max`, its limit as it reads ("max": none);
    `mem_some_us`, its wait for memory, cumulative; `oom` and `oom_kill`, `memory.events`' counts. Each only where its
    file reads: a cgroup with no memory controller, or a kernel with no PSI, leaves its keys out."""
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
    """`{"oom": n, "oom_kill": n}` from a `memory.events` (its path, or an open descriptor, read from its start); {}
    where it doesn't read."""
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
    """The cgroup's wait for a CPU and its use, in µs, cumulative: `some_us` (PSI's), `usage_us`, `nr_throttled` and
    `throttled_us` (CFS's quota); `cap`, `read_cap`'s; and its memory (`read_memory`). The cap is read first: a cgroup
    that has gone fails on the files after it."""
    cap = read_cap(cgroup)
    with open(os.path.join(cgroup, "cpu.pressure"), encoding="ascii") as f:
        some = int(f.readline().rsplit("total=", 1)[1])
    with open(os.path.join(cgroup, "cpu.stat"), encoding="ascii") as f:
        stat = {k: int(v) for k, v in (line.split() for line in f if line.strip())}
    return {"some_us": some, "usage_us": stat["usage_usec"], "nr_throttled": stat.get("nr_throttled", 0),
            "throttled_us": stat.get("throttled_usec", 0), "cap": cap, **read_memory(cgroup)}


def sample(container_id: str, out: str, root: str = ROOT, looks: int | None = None) -> int:
    """Each LOOK_S, a line in `out`, and one at once when the kernel kills a process of the cgroup (the module's text),
    until the cgroup is gone (or `looks` lines each second, for a test): 0; 1 when it was never found."""
    with open(out, "a", encoding="ascii") as f:
        def put(line: dict) -> None:
            f.write(json.dumps({"t": round(time.time(), 3), **line}) + "\n")
            f.flush()

        def gone() -> int:  # the container, with its cgroup (the module's text)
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
    """`memory.events` open, and a poll that returns when the kernel changes it; `(None, None)` where there is none."""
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
    """What a reader makes of a file's samples (a cgroup's): for each interval between two
    samples read, `[its end in s after zero_s, CPUs used, ms held to its quota, ms waited for a CPU, MiB held, ms
    waited for memory]`, the last two None where the samples have none. A `killed` line is no interval's end: its
    counts are in the next."""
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
    """The kernel's kills the samples show (the module's text), each `{"t": wall s of the sample that found it,
    "killed": how many, "own_limit": whether the cgroup's own limit was reached in the same interval, or before it with
    no kill yet, "mem", "mem_max": what it held and its limit as last read}`: `own_limit` False is the machine's kill of
    a container under its limit."""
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
    """What the cgroup above the container's counted as it went, `{"oom", "oom_kill"}` (the module's text), the
    container's own limit's `oom` with no kill yet at its last look among them; {} where it was still there at the last
    sample, or the counts weren't read."""
    gone = next((s["gone"] for s in samples if "gone" in s), {})
    return {**gone, "oom": gone["oom"] + _matched(samples)[1]} if gone else {}


# ---------------------------------------------------------------- the harness's process tree, on the host
def main(argv: list[str]) -> int:
    container_id, out, *rest = argv
    canary = None
    if rest[:1] == ["--canary"]:  # the stall canary, for the stack's life (the module's text)
        here = os.path.dirname(os.path.abspath(__file__))
        try:
            canary = subprocess.Popen([sys.executable, "-I", os.path.join(here, "canary.py"), rest[1]])
        except OSError as e:
            with open(rest[1], "a", encoding="ascii") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "missing": f"the canary didn't start: {e}"}) + "\n")
    try:
        return sample(container_id, out)
    finally:
        if canary is not None:
            canary.terminate()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
