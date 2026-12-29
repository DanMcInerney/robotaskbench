"""The host adapter (rtb/hosts/machine): what RTB believes about a machine, its locks, and the `machine` block that
every record carries. The hosts are captures in tests/fixtures/hosts/, each saying in its `what` what it is of."""

import json
import os
import platform
import re
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rtb.box.solver import Solver
from rtb.core.agents import DoNothing
from rtb.core.case import load_case
from rtb.core.provenance import stamp
from rtb.core.runner import run_episode, run_match
from rtb.fake.plant import KinematicPlant
from rtb.hosts import gpus, machine, room
from rtb.hosts.machine import linux
from rtb.hosts.machine.__main__ import main as print_machine
from rtb.testing import baselines, replay
from rtb.trial.play import not_run, write_record

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
HOSTS = FIX / "hosts"
posix = pytest.mark.skipif(machine.host().windows, reason="a POSIX host's")


def capture(name: str, **changes) -> dict:
    """A host's capture, with `changes` laid over its parts."""
    held = json.loads((HOSTS / f"{name}.json").read_text(encoding="utf-8"))
    for part, new in changes.items():
        held[part] = {**held[part], **new} if isinstance(new, dict) and isinstance(held.get(part), dict) else new
    return held


def host_of(name: str, **changes) -> machine.Host:
    return linux.of(linux.Captured(capture(name, **changes)))


@pytest.fixture
def measured(monkeypatch):
    """Records name what is measured here, not a block that this process was started with."""
    monkeypatch.delenv(machine.MACHINE_ENV, raising=False)
    stamp.cache_clear()
    yield
    stamp.cache_clear()


# ---- the hosts

def test_a_spark_has_two_classes_of_cpu_and_its_gpus_interrupts_on_two_of_them():
    """As `lscpu`, /proc/interrupts and `free` had it: ten Cortex-X925 and ten Cortex-A725 without SMT, and the GB10's
    eight lines on CPUs 10 to 17, of which two have ever fired. The capture's process was held to CPUs 0 to 15."""
    spark = host_of("spark")
    assert (spark.kind, spark.virtualisation(), spark.arch, spark.wsl) == ("linux", "none", "arm64", False)
    fast, slow = spark.classes()
    assert spark.classes_by() == "cpu_capacity"
    assert (fast.cpus, fast.capacity, fast.max_mhz, fast.kind) == (
        (5, 6, 7, 8, 9, 15, 16, 17, 18, 19), 1024, 3900.0, "Cortex-X925")
    assert (slow.cpus, slow.capacity, slow.max_mhz, slow.kind) == (
        (0, 1, 2, 3, 4, 10, 11, 12, 13, 14), 731, 2808.0, "Cortex-A725")
    assert fast.cores == tuple((i,) for i in fast.cpus) and len(slow.cores) == 10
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
    # a CPU taken offline is gone from the kernel's online list alone: its folder and its capacity stay
    less = host_of("spark", files={f"{linux.CPU}/online": "0-18\n"})
    assert less.usable().online == tuple(range(19)) and 19 not in less.classes()[0].cpus


def test_a_wsl2_guest_is_told_by_its_kernels_name_and_nothing_that_it_cant_see_is_made_up():
    """Hyper-V shows it 24 CPUs alike, and no interrupt line for the GPU."""
    guest = host_of("wsl2")
    assert (guest.kind, guest.virtualisation(), guest.wsl, guest.linux, guest.windows) == ("wsl2", "wsl2", True, True, False)
    assert machine.wsl("4.4.0-19041-Microsoft") and not machine.wsl(host_of("spark").release())
    (only,) = guest.classes()
    assert (len(only.cpus), only.capacity, only.max_mhz, only.kind, guest.classes_by()) == (24, None, None, None, None)
    assert guest.gpu_interrupts() == [] and guest.gpu_interrupt_cpus() == () and guest.wsl_gpu()
    assert guest.block()["docker"] == {"version": "28.5.2", "cpus": 24, "memory_gb": 31.1,
                                       "kernel": "6.6.87.2-microsoft-standard-WSL2", "os": "Docker Desktop"}


def test_a_guest_is_told_by_its_clocks_and_flags_and_not_by_its_makers_name():
    """EC2's own hardware (`.metal`) bears the name that its guests do."""
    guest = host_of("kvm")
    assert (guest.kind, guest.virtualisation(), guest.model()) == ("guest", "kvm", "Amazon EC2 g5.2xlarge")
    (only,) = guest.classes()
    assert only.cores == ((0, 4), (1, 5), (2, 6), (3, 7)) and only.cpus == tuple(range(8))
    assert guest.gpu_interrupt_cpus() == (5,)
    cpuinfo = capture("kvm")["files"]["/proc/cpuinfo"]
    metal = {"/proc/cpuinfo": cpuinfo.replace(" hypervisor", ""), "/sys/class/dmi/id/product_name": "c5.metal\n",
             "/sys/devices/system/clocksource/clocksource0/available_clocksource": "tsc hpet acpi_pm \n"}
    bare = host_of("kvm", files=metal)
    assert (bare.kind, bare.virtualisation()) == ("linux", "none")
    unnamed = {f"/sys/class/dmi/id/{name}": "Acme\n" for name in ("sys_vendor", "board_vendor", "bios_vendor")}
    assert host_of("kvm", files={**metal, **unnamed, "/proc/cpuinfo": cpuinfo}).virtualisation() == "hypervisor"


def test_an_x86_hybrid_has_a_class_for_each_kind_of_core_and_each_frequency():
    laptop = host_of("arrowlake")
    assert laptop.classes_by() == "core kind and highest frequency"
    assert [(c.kind, c.max_mhz, c.cpus) for c in laptop.classes()] == [
        ("core", 5400.0, tuple(range(6))), ("atom", 4500.0, tuple(range(6, 14))), ("atom", 2500.0, (14, 15))]
    integrated, discrete = laptop.gpu_interrupts()
    assert (integrated.driver, integrated.cpus) == ("i915", (14,))
    assert (discrete.driver, discrete.took, discrete.cpus) == ("nvidia", (), (9,))  # never fired: where it is routed
    assert laptop.gpu_interrupt_cpus() == (9, 14) and [c["cpus"] for c in laptop.block()["classes"]] == [6, 8, 2]


def test_a_process_may_use_what_its_container_or_the_tightest_cgroup_above_it_allows():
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


@pytest.mark.parametrize("capacities, classes", [
    ((1024, 973), [(0, 1)]), ((1024, 972), [(0,), (1,)]),  # the kernel's margin: 1024 * 1024 / 1078 = 972.7
    ((1024, 990, 960, 930), [(0, 1), (2, 3)]),  # measured from the class's top, not from the neighbour
    ((512, 1024, 1024, 500), [(1, 2), (0, 3)]), ((1024, None), [(0,)])])  # None: offline, in no class
def test_capacities_within_the_kernels_own_margin_are_one_class(capacities, classes):
    cpus = [machine.Cpu(i, online=c is not None, capacity=c, core=(i,)) for i, c in enumerate(capacities)]
    assert [c.cpus for c in machine.classes_of(cpus)[0]] == classes


def test_this_machine_is_read_as_python_reads_it_and_printed_for_a_person(capsys, measured):
    here = machine.host()
    assert here.cpu_count() == os.cpu_count() and here.name() == socket.gethostname()
    assert (here.windows, here.posix) == (os.name == "nt", os.name == "posix")
    if hasattr(os, "sched_getaffinity"):
        assert set(here.usable().affinity) == os.sched_getaffinity(0) and set(here.usable().cpus) <= os.sched_getaffinity(0)
    assert sum(len(c.cpus) for c in here.classes()) == here.cpu_count()
    assert here.platform_name() == " ".join(p for p in (platform.system(), platform.machine(), *platform.libc_ver()) if p)
    assert 0 < here.free_gb() <= here.memory().total_gb
    assert print_machine([]) == 0
    said = capsys.readouterr().out
    assert said.startswith(f"{socket.gethostname()}: {here.kind}, ") and f"CPUs: {os.cpu_count()} online" in said
    assert print_machine(["--block"]) == 0
    assert json.loads(capsys.readouterr().out) == machine.block() == here.block()
    assert print_machine(["--from", str(HOSTS / "wsl2.json")]) == 0
    assert capsys.readouterr().out.startswith("laptop: wsl2, ")


@pytest.mark.skipif(not machine.host().linux, reason="a capture is of a Linux host's files")
def test_a_capture_reads_back_as_the_machine_was_and_names_neither_it_nor_the_program_it_was_taken_in(
        tmp_path, capsys, measured):
    file = tmp_path / "here.json"
    assert print_machine(["--json", "--capture", str(file), "--what", "this machine, for a test"]) == 0
    now = json.loads(capsys.readouterr().out)
    assert print_machine(["--json", "--from", str(file)]) == 0
    now["machine"]["host"] = "host"
    assert json.loads(capsys.readouterr().out) == now
    text = file.read_text(encoding="utf-8")
    assert json.loads(text)["what"] == "this machine, for a test"
    assert json.loads(text)["uname"]["node"] == "host" and socket.gethostname() not in text.replace('"node": "host"', "")
    assert not [name for name in re.findall(r"app-[^/\\\"]+\.scope", text) if not name.startswith("app-shell-")]


# ---- its locks

def test_a_files_lock_is_one_holders_until_it_is_let_go(tmp_path):
    path = tmp_path / "slot.lock"
    assert not machine.held(path) and not path.exists()
    first = machine.Lock.take(path)
    assert first is not None and machine.held(path) and machine.Lock.take(path) is None
    first.let_go()
    assert not machine.held(path)
    with machine.file_lock(path):
        first.let_go()  # let go long ago: another's now
        assert machine.held(path)
    assert not machine.held(path)


@posix
def test_a_lock_is_free_once_let_go_whoever_has_a_copy_of_its_file_or_is_looking_at_it(tmp_path):
    """A child being started has a copy of its parent's descriptors, and `held` looks by a shared lock."""
    import fcntl

    path = tmp_path / "slot.lock"
    lock = machine.Lock.take(path)
    copy = os.dup(lock._f.fileno())
    try:
        lock.let_go()
        assert not machine.held(path)
    finally:
        os.close(copy)
    with open(path) as looking:
        fcntl.flock(looking, fcntl.LOCK_SH)
        assert not machine.held(path)


@posix
def test_a_forked_child_neither_keeps_nor_lets_go_its_parents_locks(tmp_path):
    path = tmp_path / "slot.lock"
    holder = subprocess.Popen([sys.executable, "-c", """if True:
        import os, sys, time
        from rtb.hosts.machine import Lock
        lock = Lock.take(sys.argv[1])
        if os.fork() == 0:
            lock.let_go()
            print(os.getpid(), flush=True)
            sys.stdin.read()  # until the test closes it
            os._exit(0)
        time.sleep(600)
        """, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)
    try:
        child = int(holder.stdout.readline())
        assert machine.held(path)
        holder.kill()
        holder.wait(timeout=10)
        os.kill(child, 0)  # it lives
        assert not machine.held(path)
    finally:
        holder.kill()
        holder.stdin.close()
        holder.stdout.close()


# ---- what it is asked and may not answer in time

class Docker(linux.Captured):
    """The captured Spark, whose Docker says each of `said` in turn, and then the last again."""

    def __init__(self, *said):
        super().__init__(capture("spark"))
        self.said, self.asked = list(said), 0
        self.up = super().docker()

    def docker(self):
        self.asked += 1
        said = self.said[0] if len(self.said) == 1 else self.said.pop(0)
        return self.up if said == "up" else said


def test_a_docker_that_doesnt_answer_once_is_asked_again_and_an_answer_is_kept(monkeypatch):
    silent = machine.Unanswered("`docker info` didn't answer in 5 s")
    monkeypatch.setattr(room, "ASK_AGAIN_S", 0.0)

    def on(*said) -> linux.Linux:
        host = linux.Linux(Docker(*said))
        monkeypatch.setattr(machine, "host", lambda: host)
        return host

    def version() -> str | None:
        said = room.sure(lambda: machine.host().ask_docker())
        return said and said.version

    slow = on(silent, silent, "up")
    assert version() == version() == slow.docker().version == "29.6.2" and slow.files.asked == 3
    none = on(machine.Absent("there is no `docker` on this machine"), "up")
    assert version() is None and version() is None and none.docker() is None and none.files.asked == 1

    monkeypatch.setattr(room, "ASK_S", 0.0)
    down = on(silent)
    with pytest.raises(room.NoAnswer, match="until this is answered: `docker info` didn't answer in 5 s"):
        version()
    assert down.docker() is None  # a record is told what there is
    down.files.said = ["up"]
    assert version() == "29.6.2"


def test_a_gpu_is_not_lost_to_one_slow_nvidia_smi(monkeypatch):
    slow = []

    def run(*args, **kw):
        if slow.pop(0):
            raise subprocess.TimeoutExpired(args[0], kw["timeout"])
        return subprocess.CompletedProcess(args[0], 0, "0, NVIDIA GB10, 580.95.05, [N/A], 0000000F:01:00.0\n", "")

    monkeypatch.setattr(gpus.shutil, "which", lambda name: name)
    monkeypatch.setattr(gpus, "subprocess", SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(gpus, "_drm", lambda: [])
    monkeypatch.setattr(room, "ASK_AGAIN_S", 0.0)
    for patience in (room.ASK_S, 0.0):
        slow[:] = [True, False]
        monkeypatch.setattr(gpus, "_FOUND", None)
        monkeypatch.setattr(room, "ASK_S", patience)
        if not patience:
            with pytest.raises(room.NoAnswer, match="`nvidia-smi` didn't list the machine's GPUs"):
                gpus.gpus()
        assert [g.device for g in gpus.gpus()] == ["gpu:0"]


@posix
def test_only_a_machine_without_docker_has_none(tmp_path, monkeypatch):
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


def test_no_platform_is_tested_outside_the_adapter():
    """RTB asks `machine.host()` what machine this is, and nothing else."""
    asks = re.compile(r"sys\.platform|os\.name\b|platform\.system\(|\bmsvcrt\b|\"microsoft[\"-]")
    found = [f"{path.relative_to(ROOT).as_posix()}:{n}" for path in sorted((ROOT / "rtb").rglob("*.py"))
             if ROOT / "rtb/hosts/machine" not in path.parents
             for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if asks.search(line)]
    assert not found, f"ask `machine.host()` instead: {found}"


# ---- a record's machine

def test_every_record_names_the_machine_that_made_it(tmp_path, measured):
    here = machine.block()
    assert here["host"] == socket.gethostname() and here["cpus"] == os.cpu_count() and here["kernel"] == platform.release()
    assert here["classes"] and sum(c["cpus"] for c in here["classes"]) == here["cpus"]

    def written(*under) -> dict:
        return json.loads(tmp_path.joinpath(*under, "result.json").read_text(encoding="utf-8"))

    run_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, DoNothing(), out_dir=tmp_path / "run")
    match = load_case(FIX / "v01.yaml").model_copy(update={"limit_s": 0.5})
    run_match(KinematicPlant(), match, 0, DoNothing(), DoNothing(), out_dir=tmp_path / "match")
    not_run(Solver(name="a"), {"case": "h1-go", "robot": "holybro_x500", "seed": 0}, tmp_path)
    played = written("match", "world")
    for record in (written("run", "world"), played, *played["sides"].values(), written()):
        assert record["machine"] == here


def test_a_process_rtb_started_names_its_parents_machine_and_a_trials_record_names_the_host(tmp_path, monkeypatch, measured):
    here = machine.block()
    assert json.loads(machine.environment()[machine.MACHINE_ENV]) == here
    parent = {**here, "host": "the-parent", "cpus": 128}
    monkeypatch.setenv(machine.MACHINE_ENV, json.dumps(parent))
    stamp.cache_clear()
    assert run_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, DoNothing())["machine"] == parent
    monkeypatch.setenv(machine.MACHINE_ENV, "not a block")
    assert machine.block() == here

    stamp.cache_clear()
    inside = {"success": True, "machine": {**here, "host": "3f9a1c0b7d2e", "container": True, "docker": None}}
    for brought, named in (({}, here["host"]), ({"machine": {**here, "host": "another-spark"}}, "another-spark")):
        write_record({"result": inside, **brought}, tmp_path)
        record = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
        assert record["machine"]["host"] == named and record["result"] == inside, record


def test_a_result_is_compared_with_another_machines_as_with_its_own(measured):
    result = {"success": True, "time_to_success_s": 4.0, "score": {"value": 1.0}, "sim_time_s": 4.0,
              "safety": {"contacts": [], "near_misses": [], "static_bumps": [], "falls": []},
              "platform": machine.host().platform_name(), "machine": machine.block()}
    assert replay.differences(result, {**result, "machine": {"host": "the-machine-that-recorded-it"}}) == []
    assert "machine" not in baselines.summarize(result)
