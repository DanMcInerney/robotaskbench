"""The host adapter (rtb/hosts/machine): what RTB believes about a machine, read from the machine, and the `machine`
block every record carries.

The hosts are read from tests/fixtures/hosts/, each a machine as `python -m rtb.hosts.machine --capture` saves one:
`spark.json` is an ARM64 Linux host capture (DGX Spark); `wsl2.json` (a 24-CPU WSL2 guest), `kvm.json` (a cloud's KVM
guest with a GPU) and `arrowlake.json` (Linux itself on an x86 hybrid) were written from what such machines are
documented to show, each saying so in its `what`. Nothing here boots a
container; the machine the tests run on is asked only what Python can check by another way.
"""

from __future__ import annotations

import json
import os
import platform
import re
import socket
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from rtb.hosts import machine
from rtb.hosts.machine import linux
from rtb.hosts.machine.__main__ import main as print_machine

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"
HOSTS = FIX / "hosts"


def capture(name: str, **changes) -> dict:
    """A fixture's capture, with `changes` laid over its parts (`files`, `exists`, a whole `docker`)."""
    held = json.loads((HOSTS / f"{name}.json").read_text(encoding="utf-8"))
    for part, new in changes.items():
        held[part] = {**held[part], **new} if isinstance(new, dict) and isinstance(held.get(part), dict) else new
    return held


def host_of(name: str, **changes) -> machine.Host:
    return linux.of(linux.Captured(capture(name, **changes)))


@pytest.fixture
def measured(monkeypatch):
    """No block passed in by whoever started this process (`rtb dev test` passes its own): records name what is measured
    here, and the stamp is taken again before and after."""
    from rtb.core.provenance import stamp

    monkeypatch.delenv(machine.MACHINE_ENV, raising=False)
    stamp.cache_clear()
    yield
    stamp.cache_clear()


# ------------------------------------------------------------------------------------------------ the hosts


def test_a_spark_as_captured_has_two_capacity_classes_and_its_gpus_interrupts_on_two_cpus():
    """The capture of 29 November 2026, checked that day against `lscpu`, /proc/interrupts and `free`: ten Cortex-X925
    (cpu_capacity 997 to 1024) and ten Cortex-A725 (718 and 731) are two classes, not five; no SMT; the GB10's eight
    lines are routed to CPUs 10 to 17 and the two that have ever fired did so on 10 and 12; and the capture's own
    process was held to CPUs 0 to 15 by the wave's wrapper, on a machine of 20."""
    spark = host_of("spark")
    assert (spark.kind, spark.virtualisation(), spark.arch, spark.wsl) == ("linux", "none", "arm64", False)
    fast, slow = spark.classes()
    assert spark.classes_by() == "cpu_capacity"
    assert (fast.cpus, fast.capacity, fast.max_mhz, fast.kind) == ((5, 6, 7, 8, 9, 15, 16, 17, 18, 19), 1024, 3900.0,
                                                                  "Cortex-X925")
    assert (slow.cpus, slow.capacity, slow.max_mhz, slow.kind) == ((0, 1, 2, 3, 4, 10, 11, 12, 13, 14), 731, 2808.0,
                                                                  "Cortex-A725")
    assert {c.capacity for c in spark.cpus()} == {718, 731, 997, 1017, 1024}  # what the kernel gives, CPU by CPU
    assert fast.cores == tuple((i,) for i in fast.cpus) and len(slow.cores) == 10  # each core one CPU
    (gpu,) = spark.gpu_interrupts()
    assert (gpu.device, gpu.driver, gpu.vendor, len(gpu.irqs)) == ("000f:01:00.0", "nvidia", "0x10de", 8)
    assert sorted(cpu for irq in gpu.irqs for cpu in irq.routed) == list(range(10, 18))
    assert gpu.took == (10, 12) and spark.gpu_interrupt_cpus() == (10, 12)
    usable = spark.usable()
    assert usable.online == tuple(range(20)) and usable.cpus == tuple(range(16)) and usable.count == 16
    assert (usable.cpuset, usable.quota) == (tuple(range(20)), None)
    assert spark.psi() and spark.cgroup_v2() and not spark.in_container() and not spark.wsl_gpu()
    memory = spark.memory()
    assert round(memory.total_gb, 1) == 121.7 and 0 < memory.available_gb < memory.total_gb and memory.limit_gb is None
    assert spark.free_gb() == memory.available_gb and memory.of == "MemAvailable"
    assert (spark.docker().cpus, spark.docker().version) == (20, "29.6.2")
    busy, every = spark.cpu_times()
    assert 0 < busy < every
    # a CPU taken offline is gone from the kernel's online list alone: its own folder and its capacity stay
    less = host_of("spark", files={f"{linux.CPU}/online": "0-18\n"})
    assert less.usable().online == tuple(range(19)) and 19 not in less.classes()[0].cpus


def test_a_wsl2_guest_is_told_by_its_kernels_name_and_sees_one_class_and_no_gpu_line():
    """Hyper-V shows the guest 24 CPUs alike and no interrupt line for the GPU, which is the paravirtual /dev/dxg: the
    adapter says one class told apart by nothing, and no CPU to keep a world off, and never makes either up. The two
    tests of a kernel's name that the code made before are the adapter's own (`wsl`, `wsl2`)."""
    guest = host_of("wsl2")
    assert (guest.kind, guest.virtualisation(), guest.wsl, guest.linux, guest.windows) == ("wsl2", "wsl2", True, True, False)
    assert machine.wsl(guest.release()) and machine.wsl2(guest.release())
    assert machine.wsl("5.15.167.4-microsoft-standard-WSL2+") and not machine.wsl2("4.4.0-19041-Microsoft")
    assert not machine.wsl(host_of("spark").release()) and not machine.wsl2(host_of("kvm").release())
    (only,) = guest.classes()
    assert (len(only.cpus), only.capacity, only.max_mhz, only.kind, guest.classes_by()) == (24, None, None, None, None)
    assert guest.gpu_interrupts() == [] and guest.gpu_interrupt_cpus() == () and guest.wsl_gpu()
    assert guest.block()["docker"] == {"version": "28.5.2", "cpus": 24, "memory_gb": 31.1,
                                       "kernel": "6.6.87.2-microsoft-standard-WSL2", "os": "Docker Desktop"}
    assert guest.vm_counters()[0] is None and guest.vm_commit_gb() is None  # Hyper-V's counters are Windows' to read


def test_a_clouds_kvm_guest_is_named_and_its_smt_siblings_are_whole_cores():
    """A guest is told from the machine itself by what it can read without privilege: here KVM's clock among the clock
    sources. Its 8 CPUs are 4 cores of 2 siblings, and the GPU passed through to it has a line of its own. The same
    firmware name on EC2's own hardware (`.metal`, with no hypervisor's clock or CPU flag) is no guest."""
    guest = host_of("kvm")
    assert (guest.kind, guest.virtualisation(), guest.model()) == ("guest", "kvm", "Amazon EC2 g5.2xlarge")
    (only,) = guest.classes()
    assert only.cores == ((0, 4), (1, 5), (2, 6), (3, 7)) and only.cpus == tuple(range(8))
    assert guest.gpu_interrupt_cpus() == (5,)
    held = capture("kvm")
    bare = {k: v.replace(" hypervisor", "") if k == "/proc/cpuinfo" else v for k, v in held["files"].items()}
    bare.update({"/sys/class/dmi/id/product_name": "c5.metal\n",
                 "/sys/devices/system/clocksource/clocksource0/available_clocksource": "tsc hpet acpi_pm \n"})
    metal = linux.of(linux.Captured({**held, "files": bare}))
    assert (metal.kind, metal.virtualisation()) == ("linux", "none")
    unnamed = {**bare, "/proc/cpuinfo": held["files"]["/proc/cpuinfo"], "/sys/class/dmi/id/sys_vendor": "Acme\n",
               "/sys/class/dmi/id/board_vendor": "Acme\n", "/sys/class/dmi/id/bios_vendor": "Acme\n"}
    assert linux.of(linux.Captured({**held, "files": unnamed})).virtualisation() == "hypervisor"  # there, and not named


def test_an_x86_hybrid_has_a_class_for_each_kind_of_core_and_each_frequency():
    """Arrow Lake H: P cores, E cores and low-power E cores. The kernel names two kinds (cpu_core, cpu_atom) and gives
    each CPU's highest frequency, which parts the two sorts of E core: three classes, fastest first. Its two GPUs'
    lines are found by their PCI class, whoever made them; the one that has never fired counts where it is routed."""
    laptop = host_of("arrowlake")
    p, e, low = laptop.classes()
    assert laptop.classes_by() == "core kind and highest frequency"
    assert [(c.kind, c.max_mhz, c.cpus) for c in (p, e, low)] == [("core", 5400.0, tuple(range(6))),
                                                                  ("atom", 4500.0, tuple(range(6, 14))),
                                                                  ("atom", 2500.0, (14, 15))]
    integrated, discrete = laptop.gpu_interrupts()
    assert (integrated.driver, integrated.cpus, discrete.driver, discrete.took, discrete.cpus) == ("i915", (14,), "nvidia",
                                                                                                  (), (9,))
    assert laptop.gpu_interrupt_cpus() == (9, 14)
    assert [c["cpus"] for c in laptop.block()["classes"]] == [6, 8, 2]


def test_a_containers_cgroup_limits_what_its_process_may_use_and_it_says_it_is_one():
    """In a container the root of the cgroup tree is the container's own: `--cpus 4 --memory 8g --cpuset-cpus 0-5` is
    what its process may use of the machine's 8 CPUs and 31 GB, and the block says it was measured from inside one,
    where the name is the container's and Docker can't be asked. On the host, the tightest limit from the process's
    cgroup up to the root is the one that holds."""
    inside = host_of("kvm", docker=None, affinity=list(range(6)), exists={"/.dockerenv": True},
                     files={"/proc/self/cgroup": "0::/\n", "/sys/fs/cgroup/cpu.max": "400000 100000\n",
                            "/sys/fs/cgroup/memory.max": f"{8 * 2**30}\n", "/sys/fs/cgroup/cpuset.cpus.effective": "0-5\n"})
    usable = inside.usable()
    assert (usable.cpus, usable.quota, usable.count, len(usable.online)) == (tuple(range(6)), 4.0, 4.0, 8)
    assert inside.memory().limit_gb == 8.0 and round(inside.memory().total_gb, 1) == 30.9
    block = inside.block()
    assert (block["container"], block["docker"], block["cpus"]) == (True, None, 8)
    tree = "/sys/fs/cgroup/user.slice"
    nested = host_of("kvm", files={f"{tree}/cpu.max": "200000 100000\n",
                                   f"{tree}/user-1000.slice/session-3.scope/cpu.max": "max 100000\n",
                                   f"{tree}/user-1000.slice/cpu.max": "600000 100000\n",
                                   f"{tree}/user-1000.slice/cpuset.cpus.effective": "2-7\n"})
    assert (nested.usable().quota, nested.usable().cpus, nested.usable().count) == (2.0, (2, 3, 4, 5, 6, 7), 2.0)
    assert not nested.in_container() and host_of("kvm").usable().quota is None


def test_capacities_within_the_kernels_own_margin_are_one_class():
    """`classes_of`'s rule, at its edges: a class ends where a capacity is more than the kernel's margin for "a
    greater capacity" (1078/1024) under the class's top, measured from the top, not from its neighbour."""
    def classes(*capacities):
        return [c.cpus for c in machine.classes_of([machine.Cpu(i, capacity=cap, core=(i,))
                                                     for i, cap in enumerate(capacities)])[0]]

    assert classes(1024, 973) == [(0, 1)] and classes(1024, 972) == [(0,), (1,)]  # 1024 * 1024 / 1078 = 972.7
    assert classes(1024, 990, 960, 930) == [(0, 1), (2, 3)]  # 960 is in the top's margin of 990, not of 1024
    assert classes(512, 1024, 1024, 500) == [(1, 2), (0, 3)]  # fastest first
    offline = [machine.Cpu(0, capacity=1024), machine.Cpu(1, online=False, capacity=400)]
    assert [c.cpus for c in machine.classes_of(offline)[0]] == [(0,)]  # an offline CPU is in no class


def test_this_machine_is_read_as_python_reads_it_and_printed_for_a_person(capsys, measured):
    """The machine the tests run on, against what Python says of it by another way: the CPUs online, this process's
    affinity, the host's name, the result's `platform` as it was before the adapter. `python -m rtb.hosts.machine`
    prints it, and `--block` the block a record carries."""
    here = machine.host()
    assert here.cpu_count() == os.cpu_count() and here.name() == socket.gethostname()
    assert (here.windows, here.posix) == (os.name == "nt", os.name == "posix")
    if hasattr(os, "sched_getaffinity"):
        assert set(here.usable().affinity) == os.sched_getaffinity(0) and set(here.usable().cpus) <= os.sched_getaffinity(0)
    assert sum(len(c.cpus) for c in here.classes()) == here.cpu_count()
    assert here.platform_name() == " ".join(p for p in (platform.system(), platform.machine(), *platform.libc_ver()) if p)
    assert here.describe() == f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
    assert here.describe(release=True).startswith(f"{platform.system()} {platform.release()} {platform.machine()}, ")
    assert 0 < here.free_gb() <= here.memory().total_gb
    assert print_machine([]) == 0
    said = capsys.readouterr().out
    assert said.startswith(f"{socket.gethostname()}: {here.kind}, ") and f"CPUs: {os.cpu_count()} online" in said
    assert print_machine(["--block"]) == 0
    assert json.loads(capsys.readouterr().out) == machine.block() == here.block()
    assert print_machine(["--from", str(HOSTS / "wsl2.json")]) == 0  # a capture read back, on any machine
    assert capsys.readouterr().out.startswith("laptop: wsl2, ")


def test_a_capture_holds_what_was_read_and_reads_back_the_same(tmp_path, capsys, measured):
    """`--capture` on this machine (Linux): the file it writes gives, read back, the facts it printed, all but the
    machine's name, which a capture doesn't keep."""
    if not machine.host().linux:
        pytest.skip("a capture is of a Linux host's files")
    assert print_machine(["--json", "--capture", str(tmp_path / "here.json"), "--what", "this machine, for a test"]) == 0
    now = json.loads(capsys.readouterr().out)
    held = json.loads((tmp_path / "here.json").read_text(encoding="utf-8"))
    assert held["what"] == "this machine, for a test" and "/proc/meminfo" in held["files"]
    assert print_machine(["--json", "--from", str(tmp_path / "here.json")]) == 0
    now["machine"]["host"] = "host"
    assert json.loads(capsys.readouterr().out) == now
    # a capture is made to be shown: it names neither the machine nor the application it was taken in
    text = (tmp_path / "here.json").read_text(encoding="utf-8")
    assert held["uname"]["node"] == "host" and socket.gethostname() not in text.replace('"node": "host"', "")
    assert not [name for name in re.findall(r"app-[^/\\\"]+\.scope", text) if not name.startswith("app-shell-")]


# ------------------------------------------------------------------------------------------------ a host's own way


def test_a_files_lock_is_one_holders_until_it_is_let_go(tmp_path):
    """The lock every slot, ticket and build uses: taken, it refuses another, which is how a slot is seen to be taken,
    even by this process; let go, once or more, it is free."""
    path = tmp_path / "slot.lock"
    assert not machine.held(path) and not path.exists()
    first = machine.Lock.take(path)
    assert first is not None and machine.held(path) and machine.Lock.take(path) is None
    first.let_go()
    assert not machine.held(path)
    with machine.file_lock(path):
        assert machine.held(path)
        first.let_go()  # let go long ago: another's now, and still held
        assert machine.held(path)
    assert not machine.held(path)


@pytest.mark.skipif(machine.host().windows, reason="a POSIX lock's: its open file has copies")
def test_a_lock_let_go_is_free_while_a_child_still_has_a_copy_of_its_file(tmp_path):
    """Any child a thread starts copies this process's descriptors until its exec, and a lock let go by its file's
    close alone stayed held by the copy. Here the copy is one of this process's own, held throughout."""
    lock = machine.Lock.take(tmp_path / "slot.lock")
    copy = os.dup(lock._f.fileno())
    try:
        lock.let_go()
        assert not machine.held(tmp_path / "slot.lock")
        again = machine.Lock.take(tmp_path / "slot.lock")
        assert again is not None
        again.let_go()
    finally:
        os.close(copy)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="a forked Python process's")
def test_a_forked_child_neither_keeps_nor_lets_go_its_parents_locks(tmp_path):
    """A holder forks a child, which lets its copy of the lock go and lives on. The lock stays the holder's, and once
    the holder is killed it is free, though its child still lives."""
    path = tmp_path / "slot.lock"
    holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent("""
        import os, sys, time
        from rtb.hosts.machine import Lock
        lock = Lock.take(sys.argv[1])
        if os.fork() == 0:
            lock.let_go()
            del lock
            print(os.getpid(), flush=True)
            sys.stdin.read()  # until the test closes it
            os._exit(0)
        time.sleep(600)
        """), str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)
    try:
        child = int(holder.stdout.readline())
        assert machine.held(path)  # whatever its child did with its own copy
        holder.kill()
        holder.wait(timeout=10)
        os.kill(child, 0)  # it lives
        assert not machine.held(path)
    finally:
        holder.kill()
        holder.stdin.close()
        holder.stdout.close()


def test_two_that_look_at_a_free_lock_at_once_both_find_it_free(tmp_path, monkeypatch):
    """`held` looks with a shared lock: one that looks while another does finds the lock free, as it is. With an
    exclusive lock the second took the first for a holder (a slot counted as busy that no one held)."""
    if machine.host().windows:
        pytest.skip("Windows' file locks have no shared kind in the C library RTB uses")
    path, found = tmp_path / "slot.lock", []
    machine.Lock.take(path).let_go()
    unlock, host = machine.host()._unlock_file, machine.host()

    def between(f) -> None:  # the first look has its lock and hasn't let it go: the second looks now
        monkeypatch.setattr(host, "_unlock_file", unlock)
        found.append(machine.held(path))
        unlock(f)

    monkeypatch.setattr(host, "_unlock_file", between)
    found.append(machine.held(path))
    assert found == [False, False]


class Docker(linux.Captured):
    """The captured Spark, whose Docker says each of `said` in turn, and then the last again."""

    def __init__(self, *said):
        super().__init__(capture("spark"))
        self.said, self.asked = list(said), 0
        self.up = super().docker()  # the capture's own answer

    def docker(self):
        self.asked += 1
        said = self.said[0] if len(self.said) == 1 else self.said.pop(0)
        return self.up if said == "up" else said


def test_a_docker_that_doesnt_answer_once_changes_nothing_of_the_machine(tmp_path, monkeypatch):
    """One slow `docker info` under load was remembered for its process as a machine with no Docker. Now only an
    answer, or no `docker` at all, is kept: whoever must know asks again until it has one (rtb/hosts/room.py's
    `sure`), and then says by name that it has none, while a record is told what there is."""
    from rtb.hosts import room

    silent = machine.Unanswered("`docker info` didn't answer in 5 s")
    monkeypatch.setattr(room, "ASK_AGAIN_S", 0.0)

    def on(*said) -> linux.Linux:
        host = linux.Linux(Docker(*said))
        monkeypatch.setattr(machine, "host", lambda: host)
        return host

    def version() -> str | None:
        said = room.sure(lambda: machine.host().ask_docker())
        return said and said.version

    on("up")
    assert version() == "29.6.2"
    slow = on(silent, silent, "up")
    assert version() == "29.6.2" and slow.files.asked == 3
    assert version() == "29.6.2" and slow.files.asked == 3 and slow.docker().version == "29.6.2"  # the answer is kept

    monkeypatch.setattr(room, "ASK_S", 0.0)
    down = on(silent)
    with pytest.raises(room.NoAnswer, match="until this is answered: `docker info` didn't answer in 5 s"):
        version()
    assert down.docker() is None  # a record is told what there is
    down.files.said = ["up"]
    assert version() == "29.6.2"
    none = on(machine.Absent("there is no `docker` on this machine"), "up")  # kept: nothing to ask again
    assert version() is None and version() is None and none.docker() is None and none.files.asked == 1


def test_a_gpu_is_not_lost_to_one_slow_nvidia_smi(tmp_path, monkeypatch):
    """As with Docker: one slow `nvidia-smi` sent a process's cameras to the CPU for good."""
    from rtb.hosts import gpus, room

    slow = [True, False]

    def run(*args, **kw):
        if slow.pop(0):
            raise subprocess.TimeoutExpired(args[0], kw["timeout"])
        return subprocess.CompletedProcess(args[0], 0, "0, NVIDIA GB10, 580.95.05, [N/A], 0000000F:01:00.0\n", "")

    monkeypatch.setattr(gpus.shutil, "which", lambda name: name)
    monkeypatch.setattr(gpus, "subprocess", SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(gpus, "_drm", lambda: [])
    monkeypatch.setattr(gpus, "_FOUND", None)
    monkeypatch.setattr(room, "ASK_AGAIN_S", 0.0)
    assert [g.device for g in gpus.gpus()] == ["gpu:0"]
    slow[:] = [True, False]
    monkeypatch.setattr(gpus, "_FOUND", None)
    monkeypatch.setattr(room, "ASK_S", 0.0)
    with pytest.raises(room.NoAnswer, match="`nvidia-smi` didn't list the machine's GPUs"):
        gpus.gpus()
    assert [g.device for g in gpus.gpus()] == ["gpu:0"]  # not remembered


@pytest.mark.skipif(machine.host().windows, reason="its `docker` is a shell script")
def test_only_a_machine_without_docker_has_none(tmp_path, monkeypatch):
    """What `docker info` came to, each told apart: no `docker`, no answer in time, an engine that is down (Docker's
    own JSON says so, with no server in it), words that aren't its JSON, and an answer."""
    monkeypatch.setenv("PATH", str(tmp_path))
    assert machine._ask_docker() == machine.Absent("there is no `docker` on this machine")

    def docker(script: str):
        (tmp_path / "docker").write_text(f"#!/bin/sh\n{script}\n")
        (tmp_path / "docker").chmod(0o755)
        return machine._ask_docker()

    down = docker("""echo '{"ServerErrors":["Cannot connect to the Docker daemon"]}'; exit 1""")
    assert down == machine.Unanswered("Docker's engine doesn't answer: Cannot connect to the Docker daemon")
    assert isinstance(docker("echo no JSON"), machine.Unanswered)
    assert docker("""echo '{"ServerVersion":"29.6.2","NCPU":20}'""").value["NCPU"] == 20
    monkeypatch.setattr(machine, "DOCKER_INFO_S", 0.05)
    assert docker("exec /bin/sleep 60") == machine.Unanswered("`docker info` didn't answer in 0.05 s")


def test_hyper_vs_counters_are_behind_the_adapter_alone():
    """rtb/hosts/realtime/hyperv.py moved to the adapter, and its old name is gone: whoever reads the VM asks the
    adapter. Off Windows there are none to open, and the adapter says why."""
    assert not (ROOT / "rtb" / "hosts" / "realtime" / "hyperv.py").exists()
    if not machine.host().windows:
        counters, why = machine.host().vm_counters()
        assert counters is None and "Windows" in why and machine.host().vm_commit_gb() is None


PLATFORM_TEST = re.compile(r"sys\.platform|os\.name\b|platform\.system\(|\bmsvcrt\b|\"microsoft[\"-]")
# Where a platform is still tested outside the adapter, and in at most how many lines: bl_common.py alone. It runs in
# Blender's own Python, where rtb can't be imported, and its bytes are in every world's scene's key
# (rtb/blender/scene.py). The rest were swept when wave 1's branches were joined (29 November 2026).
STILL_TESTED = {"rtb/blender/bl_common.py": 1}


@pytest.mark.contract
def test_no_platform_is_tested_outside_the_adapter_but_where_it_is_listed():
    """RTB asks one adapter what machine this is: no `sys.platform`, `os.name`, `platform.system()`, `msvcrt` or
    kernel named "microsoft" in rtb/ outside rtb/hosts/machine/, but in the files still to sweep, and no more lines of
    it there than there were."""
    found: dict[str, list[int]] = {}
    for path in sorted((ROOT / "rtb").rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        if name.startswith("rtb/hosts/machine/"):
            continue
        lines = [n for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if PLATFORM_TEST.search(line)]
        if lines:
            found[name] = lines
    over = {name: lines for name, lines in found.items() if len(lines) > STILL_TESTED.get(name, 0)}
    assert not over, f"a platform is tested outside rtb/hosts/machine (ask `machine.host()` instead): {over}"


# ------------------------------------------------------------------------------------------------ a record's machine


def test_every_record_names_the_machine_that_made_it(tmp_path, monkeypatch, measured):
    """A world's result.json, a match's and each side's result in it, a trial's own result.json and the suite's own
    record each carry `machine`: this machine's block, the same in all of them. A run's report names the machine that
    played each trial (tests/test_run.py)."""
    from rtb.core.agents import DoNothing
    from rtb.core.case import load_case
    from rtb.core.runner import run_episode, run_match
    from rtb.fake.plant import KinematicPlant
    from rtb.box.solver import Solver
    from rtb.trial.play import not_run
    from rtb.testing import suite

    here = machine.block()
    assert here["host"] == socket.gethostname() and here["cpus"] == os.cpu_count() and here["kernel"] == platform.release()
    assert here["classes"] and sum(c["cpus"] for c in here["classes"]) == here["cpus"] and "gpus" not in here

    result = run_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, DoNothing(), out_dir=tmp_path / "run")
    assert result["machine"] == here == json.loads((tmp_path / "run" / "world" / "result.json").read_text())["machine"]

    match = load_case(FIX / "v01.yaml").model_copy(update={"limit_s": 0.5})
    run_match(KinematicPlant(), match, 0, DoNothing(), DoNothing(), out_dir=tmp_path / "match")
    record = json.loads((tmp_path / "match" / "world" / "result.json").read_text(encoding="utf-8"))
    assert record["machine"] == record["sides"]["a"]["machine"] == record["sides"]["b"]["machine"] == here

    not_run(Solver(name="a"), {"case": "h1-go", "robot": "crazyflie", "seed": 0}, tmp_path)
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["machine"] == here

    monkeypatch.setattr(suite, "REPO", tmp_path)
    monkeypatch.setattr(suite, "OUT", tmp_path / "suite")
    monkeypatch.setattr(suite, "_pytest", lambda selects, *a: [{"name": "quick", "passed": True, "seconds": 0.0, "clock": "",
                                                                "counts": {"passed": 1, "skipped": 0}}])
    monkeypatch.setattr(suite, "_fingerprint", lambda: None)
    monkeypatch.setattr(suite, "git_commit", lambda: ("0" * 40, False))
    assert suite.run("quick") == 0
    assert json.loads((tmp_path / "suite" / "last.json").read_text(encoding="utf-8"))["machine"] == here


def test_a_process_rtb_started_names_its_parents_machine_and_a_trials_record_names_the_host(tmp_path, monkeypatch,
                                                                                           measured):
    """A test worker and a world's process are given the block their parent measured (`RTB_MACHINE`,
    `machine.environment`), so their records name the host's machine and ask Docker nothing. A trial's own record is
    written on the host (rtb/trial/play.py's `write_record`) and names the host's machine, whatever the world's result
    it holds saw from inside a container (`container: true`); a record brought from the machine that played it keeps
    that machine."""
    from rtb.core.agents import DoNothing
    from rtb.core.case import load_case
    from rtb.core.provenance import stamp
    from rtb.core.runner import run_episode
    from rtb.fake.plant import KinematicPlant
    from rtb.trial.play import write_record

    here = machine.block()
    assert json.loads(machine.environment()[machine.MACHINE_ENV]) == here
    parent = {**here, "host": "the-parent", "cpus": 128}
    monkeypatch.setenv(machine.MACHINE_ENV, json.dumps(parent))
    stamp.cache_clear()
    assert run_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, DoNothing())["machine"] == parent
    monkeypatch.setenv(machine.MACHINE_ENV, "not a block")
    assert machine.block() == here  # nothing usable passed in: measured here

    stamp.cache_clear()
    inside = {"success": True, "machine": {**here, "host": "3f9a1c0b7d2e", "container": True, "docker": None}}
    write_record({"result": inside}, tmp_path)
    written = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert written["machine"] == here and written["result"] == inside, written  # each says what it saw
    write_record({"result": inside, "machine": {**here, "host": "another-spark"}}, tmp_path)
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["machine"]["host"] == "another-spark"


def test_the_machine_enters_no_cache_key_no_baseline_and_no_replays_comparison(monkeypatch, measured):
    """A record names its machine and nothing is keyed or compared by it: the episode cache's key is the same whatever
    machine the record would name, a baseline's summary of a result leaves it out, and a replay on another machine
    differs in nothing for that."""
    from rtb.core.agents import DoNothing
    from rtb.core.case import load_case
    from rtb.fake.plant import KinematicPlant
    from rtb.core import episode_cache
    from rtb.testing import baselines, replay

    case = load_case(FIX / "f01.yaml")

    def key() -> str:
        return episode_cache.episode_key(KinematicPlant(), case, 0, DoNothing(), clock="fast", control_dt=0.05,
                                         stop_on_success=True)

    here = key()
    monkeypatch.setenv(machine.MACHINE_ENV, json.dumps({**machine.block(), "host": "another-spark", "cpus": 128}))
    assert key() == here
    result = {"success": True, "time_to_success_s": 4.0, "score": {"value": 1.0}, "sim_time_s": 4.0,
              "safety": {"contacts": [], "near_misses": [], "static_bumps": [], "falls": []},
              "platform": machine.host().platform_name(), "machine": machine.block()}
    recorded = {**result, "machine": {"host": "the-machine-that-recorded-it"}}
    assert replay.differences(result, recorded) == []
    assert "machine" not in baselines.summarize(result)
