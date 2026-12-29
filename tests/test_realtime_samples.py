"""What the machine's keeper measures beside a trial, in lines that the gate reads: each container's cgroup
(rtb/hosts/realtime/cgsample.py) and the machine's own stalls (canary.py)."""

from __future__ import annotations

import ctypes
import json
import threading
import time
from pathlib import Path

import pytest

from rtb.hosts.realtime import canary, cgsample, gate
from rtb.trial.classify import classify
from test_realtime_gate import GIB, ROBOT, row

ID = "ab" * 32
FILES = {"cpu.pressure": "some avg10=0.00 avg60=0.00 avg300=0.00 total=1500\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=900\n",
         "cpu.stat": "usage_usec 250000\nuser_usec 200000\nnr_periods 40\nnr_throttled 3\nthrottled_usec 41000\n",
         "cpu.max": "400000 100000\n", "memory.max": f"{8 * GIB}\n",
         "memory.pressure": "some avg10=0.00 avg60=0.00 avg300=0.00 total=4200\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=100\n"}
SYSTEMD, CGROUPFS = f"system.slice/docker-{ID}.scope", f"docker/{ID}"


def cgroup(folder: Path, oom=0, oom_kill=0, held=3 * GIB) -> Path:
    """A container's cgroup, as the kernel shows it."""
    folder.mkdir(parents=True, exist_ok=True)
    events = f"low 0\nhigh 0\nmax 7\noom {oom}\noom_kill {oom_kill}\noom_group_kill 0\n"
    for name, text in {**FILES, "memory.current": f"{held}\n", "memory.events": events}.items():
        (folder / name).write_text(text, encoding="ascii")
    return folder


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()]


@pytest.mark.parametrize("layout", [CGROUPFS, SYSTEMD])
def test_a_containers_cgroup_is_found_by_its_id_and_what_it_lacks_is_said(tmp_path, monkeypatch, layout) -> None:
    monkeypatch.setattr(cgsample, "LOOK_S", 0.05)
    monkeypatch.setattr(cgsample, "FIND_S", 0.0)
    box, out = cgroup(tmp_path / layout), tmp_path / "robot_cpu.jsonl"

    def look(looks=1, cid=ID) -> dict:
        assert cgsample.sample(cid, str(out), str(tmp_path), looks=looks) == (cid != ID)
        return lines(out)[-1]

    look(looks=2)
    cpu = {"some_us": 1500, "usage_us": 250000, "nr_throttled": 3, "throttled_us": 41000, "cap": "400000 100000"}
    assert len(lines(out)) == 2 and all(line.items() >= cpu.items() for line in lines(out)), lines(out)
    (box / "cpu.max").unlink()
    assert look()["cap"] is None
    (box / "cpu.max").write_text("max 100000\n", encoding="ascii")
    (box / "cpu.pressure").unlink()  # a kernel with PSI off
    assert "cpu.pressure" in look()["missing"] and look()["cap"] == "max 100000"
    assert "no cgroup for cdcdcdcdcdcd" in look(cid="cd" * 32)["missing"]


def test_a_containers_last_line_says_what_the_cgroup_above_counted_as_it_went(tmp_path, monkeypatch) -> None:
    """A kill of a container's first process takes the container's own counts with it."""
    monkeypatch.setattr(cgsample, "LOOK_S", 0.02)
    box, out, read, looks = cgroup(tmp_path / SYSTEMD), tmp_path / "robot_cpu.jsonl", cgsample.read, []
    above = box.parent / "memory.events"
    above.write_text("oom 2\noom_kill 5\n", encoding="ascii")

    def look(path: str) -> dict:
        looks.append(read(path))
        if len(looks) == 2:
            above.write_text("oom 3\noom_kill 7\n", encoding="ascii")
            box.rename(tmp_path / "gone")
        return looks[-1]

    monkeypatch.setattr(cgsample, "read", look)
    assert cgsample.sample(ID, str(out), str(tmp_path)) == 0
    assert len(lines(out)) == 3 and lines(out)[-1]["gone"] == {"oom": 1, "oom_kill": 2}, lines(out)


def test_an_agents_container_voids_a_run_by_a_kill_under_its_limit_and_its_compute_is_recorded(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cgsample, "LOOK_S", 0.02)

    def run(name: str, **after) -> tuple[dict, dict | None]:
        folder = tmp_path / name
        for looks, state in ((2, {}), (1, after)):
            cgroup(folder / SYSTEMD, **state)
            assert cgsample.sample(ID, str(folder / cgsample.AGENT_CPU), str(folder), looks=looks) == 0
        return gate.compute(folder, zero_s=lines(folder / cgsample.AGENT_CPU)[0]["t"])

    compute, void = run("machines", oom_kill=2)
    assert void["failure"] == "memory_killed" and 0.0 < void["t_s"] < 1.0, void
    assert "killed 2 process(es) in the agent's container" in void["why"] and "it held 3 GiB of its 8 GiB" in void["why"], void
    agent = compute["agent"]
    assert len(agent["seconds"]) == 2 and agent["seconds"][0][4:] == [3072.0, 0.0], agent  # MiB held, ms waited for memory
    assert agent["peak"] == {"cpus": 0.0, "throttled_ms": 0.0, "wait_ms": 0.0, "mem_mb": 3072.0, "mem_wait_ms": 0.0}, agent

    compute, void = run("own", oom=1, oom_kill=1, held=8 * GIB)
    assert void is None, void
    record = {"problems": [], "notes": [], "agent_budget": {"cpus": 4.0, "memory_gb": 8.0, "disk_gb": 10.0}}
    classify(record, {"client_connected": True, "plant": {}, "compute": compute}, "")
    assert record["valid"] is True and record["compute_peak"]["agent"]["mem_mb"] == 8192.0, record
    assert any("the agent's container at its own memory limit (it held 8 GiB of its 8 GiB)" in n and "its own doing" in n
               for n in record["notes"]), record["notes"]


def test_the_canarys_main_thread_takes_its_class_before_its_threads_and_each_line_says_it(tmp_path, monkeypatch) -> None:
    """It shares the interpreter's lock with the threads that time themselves, so no load may hold it off its CPU."""
    asked, me = [], threading.current_thread()
    monkeypatch.setattr(canary.os, "sched_setscheduler",
                        lambda pid, policy, param: asked.append((threading.current_thread() is me, param.sched_priority)))
    monkeypatch.setattr(canary, "LOOK_S", 0.1)
    out = tmp_path / canary.OUT
    assert canary.watch(str(out), 0.15) == 0
    assert asked[0] == (True, canary.PRIORITY - 1) and set(asked[1:]) == {(False, canary.PRIORITY)}, asked
    assert lines(out) and all((line["class"], line["main"]) == ("FIFO", "FIFO") for line in lines(out)), lines(out)


def hold_the_lock(ms: float) -> float:
    """Keeps the interpreter's lock for `ms` at the least, by a sleep of C's through a `PyDLL`: how long it took, ms."""
    began = time.monotonic()
    ctypes.PyDLL(None).usleep(round(ms * 1000))
    return (time.monotonic() - began) * 1000


@pytest.mark.clock
def test_a_stall_of_every_thread_is_seen_by_the_canary_and_voids_the_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(canary, "LOOK_S", 0.25)
    out = tmp_path / canary.OUT
    watching = threading.Thread(target=canary.watch, args=(str(out), 1.1), daemon=True)
    t0 = time.time()
    watching.start()
    time.sleep(0.55)  # two quiet lines first
    held_ms = hold_the_lock(150)
    watching.join(5.0)
    said = lines(out)
    assert len(said) >= 3 and len(said[0]["cpus"]) >= 1 and all(len(s["max_us"]) == len(said[0]["cpus"]) for s in said), said
    worst = max(said, key=lambda line: line["late_us"])
    assert 0.5 * held_ms <= worst["late_us"] / 1000 <= 3 * held_ms + 100, (worst, held_ms)
    made = {"seconds": [row(t) for t in range(-2, 3)], "exits": {}, "exit_s": {}, "t0_wall_ns": round(t0 * 1e9)}
    verdict = gate.judge(made, ROBOT, -1_500_000_000, canary=said)  # judged from the second the canary started in
    assert verdict["void"]["failure"] == "host_stalled" and verdict["void"]["t_s"] >= 1.5, verdict
    assert verdict["worst"]["canary_ms"] == worst["late_us"] / 1000, verdict


@pytest.mark.clock
def test_the_canary_counts_no_lateness_of_its_own_start(tmp_path, monkeypatch) -> None:
    """Its threads start one after another, each behind the others' starts. A lateness of its start would show on all of
    the first three, which are held up here; the machine's load may show on some."""
    monkeypatch.setattr(canary, "LOOK_S", 0.25)
    start, held = canary.Watch.start, []

    def slow_start(self) -> None:
        start(self)
        if len(held) < 3:
            held.append(hold_the_lock(2.5 * gate.STALL_MS))

    monkeypatch.setattr(canary.Watch, "start", slow_start)
    out = tmp_path / canary.OUT
    canary.watch(str(out), 0.3)
    assert min(held) > gate.STALL_MS and min(lines(out)[0]["max_us"][:3]) / 1000 < min(held) / 2, (lines(out)[0], held)
