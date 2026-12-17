"""`python -m rtb.hosts.machine`: what RTB believes about this machine (the package's text), for a person to check
against `lscpu`, /proc/interrupts and `free`.

- With nothing: the facts, in lines. `--json`: all of them as data (`Host.facts`). `--block`: a record's `machine`.
- `--capture FILE`: saves everything read of this machine to believe them (a Linux host's files, its kernel's name,
  Docker's answer), as JSON; `--what TEXT` says in it where it is from. It holds the host's name and its interrupt
  table and nothing of a user's.
- `--from FILE`: the same facts as such a capture gives them, on any machine: how a host nobody here can run is read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import Host, host
from .linux import Captured, Recording, of


def spans(cpus) -> str:
    """CPU numbers as the kernel writes a list of them: "0-4,10-14"; "none" for none."""
    out, run = [], []
    for cpu in [*sorted(cpus), None]:
        if run and cpu is not None and cpu == run[-1] + 1:
            run.append(cpu)
            continue
        if run:
            out.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
        run = [cpu]
    return ",".join(out) or "none"


def lines(h: Host) -> list[str]:
    """The facts as a person reads them."""
    f = h.facts()
    m = f["machine"]
    n_classes = len(f["classes"])
    by = f" by {f['classes_by']}" if f["classes_by"] else " (nothing here tells its CPUs apart)"
    out = [f"{m['host']}: {m['kind']}, {m['model'] or 'no model named'}, {m['arch']}",
           f"  kernel {m['kernel']}, {m['os']}",
           f"  virtualisation: {m['virtualisation']}; in a container: {'yes' if m['container'] else 'no'}",
           f"  CPU pressure (PSI): {'readable' if m['psi'] else 'not readable'}; cgroup v2: "
           f"{'in force' if m['cgroup_v2'] else 'not in force'}",
           f"CPUs: {m['cpus']} online, {m['cpu'] or 'no model named'}; {n_classes} class{'' if n_classes == 1 else 'es'}{by}"]
    for n, c in enumerate(f["classes"], 1):
        smt = max((len(core) for core in c["cores"]), default=1)
        siblings = f" ({smt} SMT siblings a core)" if smt > 1 else ""
        capacity = "not given" if c["capacity"] is None else c["capacity"]
        mhz = "no frequency given" if c["max_mhz"] is None else f"{c['max_mhz']:g} MHz at most"
        out.append(f"  class {n}: {c['kind'] or 'kind not named'}, {len(c['cpus'])} CPUs in {len(c['cores'])} cores{siblings}, "
                   f"capacity {capacity}, {mhz}, CPUs {spans(c['cpus'])}")
        if smt > 1:
            out.append("    cores: " + " ".join("+".join(map(str, core)) for core in c["cores"]))
    u = f["usable"]
    cpuset = "unread" if u["cpuset"] is None else spans(u["cpuset"])
    quota = "no CPU-time limit" if u["quota"] is None else f"a limit of {u['quota']:g} CPUs' time"
    out.append(f"  this process may run on {len(u['cpus'])}: CPUs {spans(u['cpus'])} (affinity {spans(u['affinity'])}, "
               f"its cgroup's set {cpuset}, {quota})")
    docker = h.docker()
    if docker is None:
        out.append("  Docker: no answer (no `docker` here, or its engine is down)")
    else:
        differs = "" if docker.cpus == m["cpus"] else f", where this kernel has {m['cpus']}"
        out.append(f"  Docker {docker.version} counts {docker.cpus} CPUs{differs} and {docker.memory_gb} GB, on kernel "
                   f"{docker.kernel} ({docker.os}), cgroup v{docker.cgroup} ({docker.cgroup_driver})")
    if not f["gpu_interrupts"]:
        out.append("GPU interrupts: no line of a GPU's here (no GPU, or a guest's paravirtual one)")
    for g in f["gpu_interrupts"]:
        vendor = f", vendor {g['vendor']}" if g["vendor"] else ""
        out.append(f"GPU interrupts: {g['device']} ({g['driver'] or 'no driver'}{vendor}), {len(g['irqs'])} lines, taken "
                   f"on CPUs {spans(g['took'])}")
        for i in g["irqs"]:
            routed = spans(i["routed"]) if i["routed"] else "unread"
            affinity = spans(i["affinity"]) if i["affinity"] else "unread"
            out.append(f"  irq {i['irq']}: {i['count']} since boot on CPUs {spans(i['took'])}; sent to {routed} of "
                       f"{affinity}; {i['name']}")
    out.append(f"  the CPUs that take a GPU's interrupts: {spans(f['gpu_interrupt_cpus'])}")
    if f["wsl_gpu"]:
        out.append("  WSL2's GPU device (/dev/dxg) is here: a container reaches the GPU through D3D12")
    mem = f["memory"]
    if "unread" in mem:
        out.append(f"Memory: unread ({mem['unread']})")
    else:
        limit = "no cgroup limit" if mem["limit_gb"] is None else f"this cgroup's limit {mem['limit_gb']:.1f} GB"
        out.append(f"Memory: {mem['total_gb']:.1f} GB, {mem['available_gb']:.1f} GB available ({mem['available_is']}); "
                   f"{limit}")
    out.append(f"Hyper-V's counters for Docker's VM: {f['hyperv_counters']}")
    out.append("A record's `machine`: " + json.dumps(m))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rtb.hosts.machine", description="What RTB believes about this machine.")
    p.add_argument("--json", action="store_true", help="every fact, as JSON")
    p.add_argument("--block", action="store_true", help="a record's `machine` block, as JSON")
    p.add_argument("--capture", type=Path, metavar="FILE", help="save what was read of this machine (Linux), with its host's name left out")
    p.add_argument("--what", default="", help="with --capture: where the capture is from, in a line")
    p.add_argument("--from", dest="source", type=Path, metavar="FILE", help="read a capture instead of this machine")
    a = p.parse_args(argv)
    if a.source is not None:
        h = of(Captured(json.loads(a.source.read_text(encoding="utf-8"))))
    elif a.capture is not None:
        if not host().linux:
            print(f"a capture is of a Linux host's files, and this is {host().system}", file=sys.stderr)
            return 2
        files = Recording()
        h = of(files)
        h.facts()  # reads everything a fact is made of
        try:
            h.cpu_times()  # and the one reading no fact shows: the machine's CPU time, which a busy share takes twice
        except OSError:
            pass
        a.capture.write_text(json.dumps(files.capture(a.what or f"a capture of {h.name()}"), indent=1) + "\n",
                             encoding="utf-8")
    else:
        h = host()
    print(json.dumps(h.facts(), indent=1) if a.json else json.dumps(h.block(), indent=1) if a.block else "\n".join(lines(h)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
