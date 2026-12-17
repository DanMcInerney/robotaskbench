"""What the world's own view cannot show, and a run is void by: a camera behind its case's rate (`camera_late`,
rtb/core/voids.py, on every host); and by the gate (rtb/hosts/realtime/gate.py; wave 1's A3) the kernel's kill of a
process in a container under its own memory limit (`memory_killed`), and the machine's own stall, which the canary
sees (`host_stalled`, rtb/hosts/realtime/canary.py); and the solver's own compute, which the record keeps beside its
budget and nothing voids by.

Each verdict is reached through `void_of` on a run's result or `gate.judge` on a made report, or through the record's
classification (rtb/trial/classify.py), with what feeds it made by the real thing where that boots nothing: the camera's own count
(rtb/render/camera.py, with a stand-in renderer), the sampler's lines from a made cgroup (cgsample.py), the canary's
from its own threads, and the harness's process read from /proc. No container, GPU or world runs here.
"""

from __future__ import annotations

import ctypes
import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rtb.core.voids import void_of, voids_of
from rtb.hosts.realtime import canary, cgsample, gate
from rtb.trial.classify import classify
from test_realtime_gate import READY_NS, ROBOT, T0_WALL_S, report, robot_cpu, row

GIB = 2**30



# ---------------------------------------------------------------- camera_late
def camera(counts: dict[int, tuple[int, int]] | None = None, hz: float = 5.0, upto: int = 9, **more) -> dict:
    """The report's `camera` (rtb/mujoco/eye.py's `Eye.report`): `hz` asked, and each second of the episode `[second,
    asked, drawn, slowest ms, refused]`, all `hz` of them in 12 ms but for `counts[second] = (asked, drawn)`; None
    there: no line."""
    counts, whole = counts or {}, (int(hz), int(hz))
    seconds = [[k, *counts.get(k, whole), 12.0 if k not in counts else 240.0, 0] for k in range(upto)
               if counts.get(k, 0) is not None]
    return {"hz": hz, "seconds": seconds, **more}


def _ran(camera_report: dict, gated: bool) -> dict:
    """A wall-clock run's result with this camera: on the real-time host, judged by its gate, or on a host with none
    (the Crazyflie's)."""
    plant = {"gate": gate.judge({**report(), "camera": camera_report}, ROBOT, READY_NS)} if gated else {}
    return {"client_connected": True, "clock": {"mode": "realtime", "lag_flagged": False},
            "plant": {**plant, "camera": camera_report}}


@pytest.mark.parametrize("gated", [True, False], ids=["gated", "no-gate"])
def test_a_camera_behind_its_cases_rate_voids_the_run_naming_the_second_what_was_asked_and_what_came(gated) -> None:
    """On the real-time host and on a host with no gate alike: a Crazyflie whose camera drew nothing for seconds counted
    until 30 November 2026, its rate judged by the gate it does not have."""
    assert void_of(_ran(camera(), gated)) is None
    # 4 of 5 is one picture a camera missed, and counts; 3 of 5 is a camera behind
    assert void_of(_ran(camera({3: (4, 4)}), gated)) is None
    void = void_of(_ran(camera({3: (3, 3), 5: (2, 2)}), gated))
    assert void["failure"] == "camera_late" and void["t_s"] == 3.0, void  # the first such second, on the episode's clock
    assert "drew 3 of the 5 pictures a second its case asks in the second from t 3 s (3 asked of it" in void["why"], void
    assert "240 ms" in void["why"] and "run it again" in void["why"], void  # the slowest, and what to do
    # a second with no line among those that had requests is a camera stuck through it: nothing drawn
    stuck = _ran(camera({4: None}), gated)
    assert void_of(stuck)["t_s"] == 4.0 and "drew 0 of the 5" in void_of(stuck)["why"], stuck
    record = {"problems": [], "notes": []}
    classify(record, stuck, "")
    assert record["valid"] is False and record["problems"] == [f"void, camera_late: {void_of(stuck)['why']}"], record
    # the last second with a request may not have ended, and is not judged
    assert void_of(_ran(camera({8: (2, 1)}), gated)) is None
    # the Microduck's 30 a second: 24 are enough, 23 are not
    for drawn, voids in ((24, False), (23, True)):
        assert (void_of(_ran(camera({2: (drawn, drawn)}, hz=30.0), gated)) is not None) == voids, drawn


def test_the_fast_clock_never_voids_by_its_lag_or_a_late_camera_but_a_failed_one_voids_on_any() -> None:
    """A run on `clock: fast` waits for no picture and lags behind nothing, so neither its lag nor its camera's rate
    voids it; a renderer that stopped is RTB's failure on any clock. On the real-time host the world keeps the wall's
    time whatever the episode's clock says, as its gate shows, so there its camera's rate is judged. The clock's own
    lag voids a wall-clock run where there is no gate; where there is one, it judges the world's lag itself."""
    late, stopped = camera({3: (0, 0)}), camera(error="RuntimeError('lost')", error_t=6.2)
    for seen, gated, voided in ((late, False, []), (late, True, ["camera_late"]), (stopped, False, ["camera_failed"]),
                                (stopped, True, ["camera_failed"])):
        fast = {**_ran(seen, gated=gated), "clock": {"mode": "fast", "lag_flagged": not gated}}
        assert [v["failure"] for v in voids_of(fast)] == voided, fast
    lagged = {"mode": "realtime", "lag_flagged": True, "max_lag_s": 1.4, "max_lag_t": 7.35}
    assert voids_of({**_ran(camera(), gated=False), "clock": lagged}) == [
        {"failure": "world_lag", "t_s": 7.35, "why": "real-time lag passed 1 s"}]
    assert voids_of({**_ran(camera(), gated=True), "clock": lagged}) == []


@pytest.mark.parametrize(("seen", "void"), [
    (camera(), None), (camera({3: (3, 3)}), "camera_late"), (camera(error="RuntimeError('lost')", error_t=6.2), "camera_failed")])
def test_the_machines_keeper_is_told_a_run_its_camera_voided_as_the_record_is(tmp_path, seen, void) -> None:
    """The kit writes what voided its run for the machine's keeper (`JUDGED`, by which its target moves): the
    camera's voids among them, though the gate judges them no more, and the gate in the result is its own."""
    from types import SimpleNamespace

    from rtb.hosts.realtime import JUDGED
    from rtb.hosts.realtime import kit as kits

    class Kit(kits.RealtimeKit):
        def build(self, *a, **k):
            raise NotImplementedError

    kit = Kit.__new__(Kit)  # only what `own_report` reads: an episode on a host whose world was never late
    kit.REALTIME, kit.out, kit.stall, kit.pictures = ROBOT, str(tmp_path), None, None
    kit.phase = kits.Episode(SimpleNamespace(report=report), READY_NS)
    kit.camera_report = lambda: seen
    own = kit.own_report()
    told = json.loads((tmp_path / JUDGED).read_text(encoding="utf-8"))["judged"]
    assert own["gate"]["void"] is None and told["void"] == void and told["faulted"] is False, (own, told)
    result = {"clock": {"mode": "realtime"}, "plant": {**own, "camera": seen}}
    assert (void_of(result) or {}).get("failure") == void, result


def test_the_worst_the_gate_saw_names_the_cameras_slowest_picture() -> None:
    seen = gate.judge({**report(), "camera": camera({3: (3, 3)})}, ROBOT, READY_NS)
    assert seen["worst"]["camera_ms"] == 240.0 and seen["void"] is None, seen  # the run's void by it is not the gate's
    assert gate.judge(report(), ROBOT, READY_NS)["worst"]["camera_ms"] is None  # a run without a camera


def test_a_camera_that_stopped_is_void_by_its_stop_and_its_rate_is_judged_only_before_it() -> None:
    """The camera's own stop (`camera_failed`) and its rate are two voids that never name one second twice: from the
    second of the picture it stopped on, no picture comes, and that is the stop's."""
    stopped = camera({6: (1, 0), 7: (0, 0), 8: (0, 0)}, error="RuntimeError('the EGL context was lost')", error_t=6.2)
    ran = _ran(stopped, gated=True)  # its seconds before the stop were at its rate
    assert [v["failure"] for v in voids_of(ran)] == ["camera_failed"]
    record = {"problems": [], "notes": []}
    classify(record, ran, "")
    assert record["valid"] is False and record["problems"][0].startswith("void, camera_failed: the robot's camera stopped at 6.2 s")
    # one that fell behind first and then stopped is both, each from its own second, the earlier first
    both = _ran(camera({2: (3, 3), 6: (1, 0)}, error="RuntimeError('lost')", error_t=6.2), gated=True)
    assert [(v["failure"], v["t_s"]) for v in voids_of(both)] == [("camera_late", 2.0), ("camera_failed", 6.2)]


class _Link:
    """A camera's part on a renderer that draws nothing (rtb/render/link.py), each picture taking `took` s (set as
    the test goes)."""

    said, took = {"device": "cpu", "gl": "a stand-in", "scene": {}, "part": {}}, 0.0

    release = None

    def draw(self, poses: dict) -> tuple[float, list[np.ndarray]]:
        if self.release is not None:
            assert self.release.wait(5)
        time.sleep(self.took)
        return 1e3 * self.took, [np.zeros((48, 64, 3), np.uint8)]

    def close(self) -> None:
        pass


@pytest.fixture
def camera_eye(monkeypatch):
    from types import SimpleNamespace

    from rtb.mujoco.eye import Drawing, Eye
    from rtb.render import camera as cameras, link

    renderer = _Link()
    monkeypatch.setattr(link, "join", lambda scene, part, npz=None: renderer)
    monkeypatch.setattr(cameras, "scene_of", lambda world, samples, people: {"visual": "v", "people": None,
                                                                              "samples": samples})
    monkeypatch.setattr("rtb.mujoco.eye.camera_pose", lambda adapter, cfg: [0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    data = SimpleNamespace(time=0.0)
    adapter = SimpleNamespace(camera_latency_s=0.0, camera_housing=(), camera_sees_self=False, view_poses=lambda: None)
    plant = SimpleNamespace(data=data, movers=[], pellets=None, adapters={"robot": adapter}, object_bodies={},
                            station_bodies=[])
    eye = Eye(plant, "robot", {"hz": 5.0})
    cam = cameras.Camera("house", width=64, height=48)
    eye._to(Drawing(cam))
    try:
        yield eye, renderer, data, cam
    finally:
        eye.close()
        assert eye.report() is None  # closed, as of a robot whose camera is off


def test_last_exposure_in_flight_can_still_meet_the_deadline(camera_eye):
    eye, renderer, data, cam = camera_eye
    for data.time in (0., .2, .4):
        eye.tick()
        cam.asked.picture(5)
    renderer.release = threading.Event()
    try:
        data.time = .6
        eye.tick()  # fourth exposure is accepted but still being drawn
        data.time = 1.
        eye.tick()
        assert eye.report()["seconds"][0][1:3] == [4, 3]
        assert not eye.failed(realtime=True)
    finally:
        renderer.release.set()
    cam.asked.picture(5)
    assert not voids_of(_ran(eye.report(), gated=False))
    data.time = 3.  # a whole second without any requests must still count
    eye.tick()
    assert eye.failed(realtime=True)


def test_a_cameras_own_count_of_each_second_and_its_rate_void_the_run_of_a_renderer_too_slow_for_it(camera_eye) -> None:
    """End to end but for the GPU and the world: the real camera (rtb/render/camera.py) with a stand-in renderer,
    asked by the plant's own eye (rtb/mujoco/eye.py), counts, by the second of each picture's time, what it was asked,
    what it drew and what it refused while it drew; its report carries the rate asked of it; and a renderer too slow
    for that rate voids the run."""
    eye, renderer, data, cam = camera_eye
    for k in range(10):  # seconds 0 and 1: five pictures each, each drawn before the next is due
        data.time = 0.2 * k
        eye.tick()
        assert cam.asked.picture(5.0)["t"] == round(data.time, 4)
    renderer.took = 0.05  # second 2: the renderer is slow, and the requests due while it draws are refused
    slow = None
    for data.time in (2.0, 2.2, 2.4):
        eye.tick()
        slow = slow or cam.asked
        assert cam.asked is slow
    slow.picture(5.0)
    renderer.took = 0.0
    for data.time in (2.8, 3.0):  # second 3, the last: not yet whole
        eye.tick()
        assert cam.asked.picture(5.0)["t"] == data.time
        assert eye.failed(realtime=True) == (data.time == 3.0)
    assert not eye.failed(realtime=False)
    eye.adapter.on_wall_clock = True
    assert eye.failed(realtime=False)
    said = eye.report()
    assert [row[:3] + row[4:] for row in said["seconds"]] == [[0, 5, 5, 0], [1, 5, 5, 0], [2, 2, 2, 2], [3, 1, 1, 0]], said
    assert said["seconds"][2][3] >= 50.0, said  # the slowest of each second, ms
    assert said["hz"] == 5.0 and said["frames"] == 13, said
    void = void_of(_ran(said, gated=False))
    assert void["failure"] == "camera_late" and void["t_s"] == 2.0 and "drew 2 of the 5" in void["why"], void


# ---------------------------------------------------------------- memory_killed
def memory(samples: list[dict], kills: dict[int, tuple[int, int]], mem_gb: float = 1.2, limit_gb: float | None = 8.0) -> list[dict]:
    """`samples` (test_realtime_gate's `robot_cpu`) with the memory's counts (cgsample.py's): `kills[t] = (oom,
    oom_kill)` raises them from second `t`'s sample on."""
    oom = oom_kill = 0
    for t, sample in enumerate(samples):
        d_oom, d_kill = kills.get(t, (0, 0))
        oom, oom_kill = oom + d_oom, oom_kill + d_kill
        sample.update(mem=round(mem_gb * GIB), mem_max="max" if limit_gb is None else str(round(limit_gb * GIB)),
                      mem_some_us=0, oom=oom, oom_kill=oom_kill)
    return samples


def test_the_kernels_kill_in_a_container_under_its_own_limit_voids_the_run_and_one_at_its_limit_does_not() -> None:
    """How the two are told apart: `memory.events` counts every kill of a process of the cgroup (`oom_kill`) and, apart,
    the times the cgroup's own limit was reached (`oom`). A kill with no such time is the machine's."""
    machines = gate.judge(report(), ROBOT, READY_NS, robot_cpu=memory(robot_cpu(), {14: (0, 1)}))
    void = machines["void"]
    assert void["failure"] == "memory_killed" and void["t_s"] == pytest.approx(3.6), machines  # second 14, from 10.4
    assert "killed 1 process(es) in the robot's container while it was under its own limit" in void["why"], void
    assert "it held 1.2 GiB of its 8 GiB" in void["why"] and "fewer stacks at once or more memory free" in void["why"], void
    assert machines["killed"] == [{"t_s": pytest.approx(3.6), "why": void["why"], "own_limit": False}], machines
    own = gate.judge(report(), ROBOT, READY_NS, robot_cpu=memory(robot_cpu(), {14: (1, 1)}, mem_gb=8.0))
    assert own["void"] is None and own["scored"] == [], own  # the container's own doing: no void of the machine's
    assert own["killed"][0]["own_limit"] is True and "at its own memory limit" in own["killed"][0]["why"], own
    # a kill in the boot is the boot's, and samples with no memory counts (an older sampler's) judge nothing
    assert gate.judge(report(), ROBOT, READY_NS, robot_cpu=memory(robot_cpu(), {5: (0, 1)}))["void"] is None
    assert "killed" not in gate.judge(report(), ROBOT, READY_NS, robot_cpu=robot_cpu())
    # the machine's kill is named before the death it caused in the same second
    died = gate.judge(report(exits={"spawner": (0, 9.0), "loop": (-9, 14.6)}), ROBOT, READY_NS,
                      robot_cpu=memory(robot_cpu(), {14: (0, 1)}))
    assert died["void"]["failure"] == "memory_killed" and died["scored"] == [{**died["scored"][0], "failure": "died"}], died


def test_a_kill_is_matched_to_the_limit_reached_before_it_whichever_look_shows_each() -> None:
    """The kernel counts a limit reached (`oom`) before the kill it makes (`oom_kill`), so a look may fall between them.
    Each limit reached answers for one kill after it, at its look or a later one; and for none once a look NO_KILL_S on
    has shown no kill, so the machine's next is the machine's. Before, a kill whose limit the look before had shown was
    the machine's, and voided a run whose solver had filled its own memory."""
    def own(kills: dict[int, tuple[int, int]]) -> tuple[list[bool], float | None]:
        """Whether each kill is at its own limit, as the gate has it of the robot's container and the seal of the
        agent's, and when the run is void."""
        samples = memory(robot_cpu(), kills)
        verdict = gate.judge(report(), ROBOT, READY_NS, robot_cpu=samples)
        void, at_limit = gate.memory_killed(samples, "the agent's", T0_WALL_S + READY_NS / 1e9)
        found = [kill["own_limit"] for kill in verdict["killed"]]
        assert (void is None, len(at_limit)) == (verdict["void"] is None, sum(found)), (void, verdict)
        assert void is None or void["failure"] == verdict["void"]["failure"] == "memory_killed"
        return found, void and void["t_s"]

    assert own({14: (1, 0), 15: (0, 1)}) == ([True], None)  # a look between the two
    assert own({14: (2, 0), 15: (0, 1), 16: (0, 1)}) == ([True, True], None)  # two limits, then a kill for each
    assert own({13: (1, 1), 14: (1, 0), 15: (0, 1)}) == ([True, True], None)
    for kills, found, t_s in (({14: (1, 0), 15: (0, 1), 16: (0, 1)}, [True, False], 6.1),  # its limit answered for one
                              ({14: (1, 1), 15: (0, 1)}, [True, False], 5.1),
                              ({14: (1, 0), 17: (0, 1)}, [False], 7.1)):  # a limit reached with no kill, long before
        assert own(kills) == (found, pytest.approx(t_s)), kills


def _cgroup(root: Path, cid: str, *, oom: int, oom_kill: int, held: int) -> Path:
    cgroup = root / "system.slice" / f"docker-{cid}.scope"
    cgroup.mkdir(parents=True, exist_ok=True)
    (cgroup / "cpu.pressure").write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=1500\n", encoding="ascii")
    (cgroup / "cpu.stat").write_text("usage_usec 250000\nnr_throttled 0\nthrottled_usec 0\n", encoding="ascii")
    (cgroup / "cpu.max").write_text("400000 100000\n", encoding="ascii")
    (cgroup / "memory.current").write_text(f"{held}\n", encoding="ascii")
    (cgroup / "memory.max").write_text(f"{8 * GIB}\n", encoding="ascii")
    (cgroup / "memory.pressure").write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=4200\n"
                                            "full avg10=0.00 avg60=0.00 avg300=0.00 total=100\n", encoding="ascii")
    (cgroup / "memory.events").write_text(f"low 0\nhigh 0\nmax 7\noom {oom}\noom_kill {oom_kill}\noom_group_kill 0\n",
                                          encoding="ascii")
    return cgroup


def test_the_sampler_reads_a_containers_memory_and_kills_and_the_seal_voids_only_a_kill_under_the_agents_limit(
        tmp_path, monkeypatch) -> None:
    """The agent's container, which the world does not judge: its sampler's lines (cgsample.py, a made cgroup) become the
    record's `compute` and, for a kill under its limit, the seal's void (gate.py's `compute`); a kill at its own limit is
    the solver's own doing, a note in a record that stays valid."""
    cid = "ef" * 32
    monkeypatch.setattr(cgsample, "LOOK_S", 0.02)

    def run(folder: Path, after: dict) -> tuple[dict, dict | None]:
        folder.mkdir()
        _cgroup(tmp_path / folder.name, cid, oom=0, oom_kill=0, held=3 * GIB)
        out = folder / cgsample.AGENT_CPU
        assert cgsample.sample(cid, str(out), str(tmp_path / folder.name), looks=2) == 0
        _cgroup(tmp_path / folder.name, cid, **after)
        assert cgsample.sample(cid, str(out), str(tmp_path / folder.name), looks=1) == 0
        return gate.compute(folder, zero_s=json.loads(out.read_text().splitlines()[0])["t"])

    compute, void = run(tmp_path / "machines", {"oom": 0, "oom_kill": 2, "held": 3 * GIB})
    assert void["failure"] == "memory_killed" and "killed 2 process(es) in the agent's container" in void["why"], void
    assert "it held 3 GiB of its 8 GiB" in void["why"] and 0.0 < void["t_s"] < 1.0, void
    agent = compute["agent"]
    assert len(agent["seconds"]) == 2 and agent["seconds"][0][4:] == [3072.0, 0.0], agent  # MiB held, ms waited for memory
    assert agent["peak"] == {"cpus": 0.0, "throttled_ms": 0.0, "wait_ms": 0.0, "mem_mb": 3072.0, "mem_wait_ms": 0.0}, agent
    compute, void = run(tmp_path / "own", {"oom": 1, "oom_kill": 1, "held": 8 * GIB})
    assert void is None and len(compute["agent"]["killed_at_its_limit"]) == 1, compute
    record = {"problems": [], "notes": [], "agent_budget": {"cpus": 4.0, "memory_gb": 8.0, "disk_gb": 10.0}}
    classify(record, {"client_connected": True, "plant": {}, "compute": compute}, "")
    assert record["valid"] is True and record["compute_peak"]["agent"]["mem_mb"] == 8192.0, record
    assert any("the agent's container at its own memory limit (it held 8 GiB of its 8 GiB)" in n and "its own doing" in n
               for n in record["notes"]), record["notes"]


def test_a_robots_container_that_ended_is_void_unless_a_solver_could_have_ended_it(tmp_path, monkeypatch) -> None:
    """A kill of the container's first process leaves neither a unit's exit nor the container's own counts (the B601, with
    no loop to fall, just failed its task). The cgroup above keeps its own counts, and the sampler's last line says how
    they rose as the container went (a made cgroup here: the kernel's kill of a machine out of memory is not one to
    cause). On a robot with a login, only a kill with no limit reached voids the run; on one with none, its end does."""
    monkeypatch.setattr(cgsample, "LOOK_S", 0.02)
    read = cgsample.read

    def went(name: str, oom: int, oom_kill: int) -> list[dict]:
        """A container's samples, whose cgroup goes just after its second look, as the one above counts this many
        limits reached and kills more."""
        cid, root, looks = "ab" * 32, tmp_path / name, []
        cgroup = _cgroup(root, cid, oom=0, oom_kill=0, held=3 * GIB)
        above = cgroup.parent / "memory.events"
        above.write_text("oom 2\noom_kill 5\n", encoding="ascii")

        def look(path: str) -> dict:
            looks.append(read(path))
            if len(looks) == 2:
                above.write_text(f"oom {2 + oom}\noom_kill {5 + oom_kill}\n", encoding="ascii")
                cgroup.rename(root / "gone")
            return looks[-1]

        monkeypatch.setattr(cgsample, "read", look)
        out = root / "robot_cpu.jsonl"
        assert cgsample.sample(cid, str(out), str(root)) == 0
        lines = [json.loads(s) for s in out.read_text(encoding="ascii").splitlines()]
        assert len(lines) == 3 and "gone" in lines[-1], lines
        return [*robot_cpu(upto=15), {**lines[-1], "t": T0_WALL_S + 15.0}]

    b601 = replace(ROBOT, units=(), limits=replace(ROBOT.limits, loop=None, loop_hz=0))  # a login, and no loop
    ended = {**report(), "launcher_gone": True, "launcher_gone_s": 14.6}
    machines = gate.judge(ended, b601, READY_NS, robot_cpu=went("machines", 0, 1))
    void = machines["void"]
    assert void["failure"] == "robot_gone" and void["t_s"] == pytest.approx(4.2), machines  # 14.6, from 10.4
    assert void["cause"] == "host" and "1 process(es) killed for memory and 0 limit(s) reached" in void["why"], void
    for name, counts in (("own limit", (1, 1)), ("no kill", (0, 0))):  # a solver's doing, for all anyone can tell
        open_ = gate.judge(ended, b601, READY_NS, robot_cpu=went(name, *counts))
        assert open_["void"] is None and open_["scored"] == [], (name, open_)
        assert open_["robot_gone"]["t_s"] == pytest.approx(4.2) and "nothing says whose" in open_["robot_gone"]["why"]
    # its own limit, reached at the last look, and the kill that ended it just after
    split = [*memory(robot_cpu(upto=15), {14: (1, 0)}), {"t": T0_WALL_S + 15.0, "gone": {"oom": 0, "oom_kill": 1}}]
    open_ = gate.judge(ended, b601, READY_NS, robot_cpu=split)
    assert open_["void"] is None and "1 limit(s) reached" in open_["robot_gone"]["why"], open_
    # its symptoms are judged as ever where nothing says the machine ended it
    slow = {**report(row(15, loop=0)), "launcher_gone_s": 14.6}
    assert [s["failure"] for s in gate.judge(slow, ROBOT, READY_NS)["scored"]] == ["loop_slow"]
    no_login = replace(b601, login=None)
    assert gate.judge(ended, no_login, READY_NS, robot_cpu=robot_cpu())["void"]["failure"] == "robot_gone"
    flooded = gate.judge(ended, no_login, READY_NS, robot_cpu=robot_cpu(used=1.0))  # its computer full: a solver's traffic
    assert flooded["void"] is None and "only a solver's traffic" in flooded["robot_gone"]["why"], flooded
    # before the episode's 0 no solver has acted, on any robot; and a report from before the time was kept says nothing
    early = gate.judge({**ended, "launcher_gone_s": 10.2}, b601, READY_NS)["void"]
    assert early["failure"] == "robot_gone" and early["t_s"] == 0.0 and gate.GAP in early["why"], early
    old = gate.judge({**report(), "launcher_gone": True}, no_login, READY_NS)
    assert old["void"] is None and "robot_gone" not in old, old


def test_a_world_the_kernel_killed_before_its_result_is_void_by_dockers_word(tmp_path, monkeypatch) -> None:
    """A kill of a container's first process takes its cgroup's counts with it (cgsample.py's text): of the world's,
    which then writes no result and tells no ending, Docker's `OOMKilled` is what is left, and the seal's result is the
    void. So it is of a world that still runs, or that told a crash, with a process of it killed."""
    from rtb.core.ending import Stopped, WorldCrashed, telling
    from rtb.core.world import REPO
    from rtb.hosts import docker_cli
    from rtb.trial import trial as seal

    said = {"state": "false 137 true"}
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: said["state"] if docker_cli.STATE in args else "")
    episode = seal.Trial(REPO / "tests" / "fixtures" / "w01.yaml", 0, tmp_path, robot="crazyflie")
    episode.life.state = seal.L.Running()
    result = episode.result(wait_s=0.0)
    assert result["void"]["failure"] == "memory_killed" and "ended the world's container" in result["void"]["why"], result
    assert episode.ended == Stopped(137, True, None)
    said["state"] = "true 0 true"  # it still runs, with a process of it killed
    assert episode.result(wait_s=0.0)["void"]["failure"] == "memory_killed" and episode.ended is None
    record = {"problems": [], "notes": []}
    classify(record, result, "")
    assert record["valid"] is False and record["problems"][0].startswith("void, memory_killed: "), record
    said["state"] = "false 2 false"  # a world that ended some other way with no result is no void: as it always was
    assert episode.result(wait_s=0.0) is None and episode.ended == Stopped(2, False, None)
    with pytest.raises(RuntimeError), telling(tmp_path) as world:  # a child's kill that crashed it is as much memory's
        world.ready({"ready": "tcp://0.0.0.0:7555"})
        raise RuntimeError("the firmware's process is gone")
    assert episode.result(wait_s=0.0) is None and isinstance(episode.ended.told, WorldCrashed)
    said["state"] = "false 2 true"
    assert episode.result(wait_s=0.0)["void"]["failure"] == "memory_killed"


def test_a_world_removed_under_its_trial_is_seen_to_stop_at_once_and_its_trial_is_void(tmp_path, monkeypatch) -> None:
    """A world's container that Docker has no more was removed under its trial, by the machine's keeper or by hand:
    RTB starts no world with `--rm`, and no solver reaches Docker. Its trial sees it stop at its next look, before it
    was ready or after, and is void, so its run plays it again. Docker that does not answer is still no word that it
    stopped. Until 2 December 2026 Docker's "no such object" was taken for no answer, so for a world that ran: three
    trials whose worlds a keeper had removed sat to their limits and were kept as not judged (the review's K2)."""
    from rtb.core.ending import MachineUnready, Stopped
    from rtb.core.world import REPO
    from rtb.hosts import docker_cli
    from rtb.trial import trial as seal

    said = {"state": "Error: No such object: rtb-world-0\n"}
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: said["state"] if docker_cli.STATE in args else "")
    episode = seal.Trial(REPO / "tests" / "fixtures" / "w01.yaml", 0, tmp_path, robot="crazyflie")
    episode.life.state = seal.L.Running()
    assert episode.over()
    result = episode.result(wait_s=0.0)
    assert result["void"]["failure"] == "world_gone" and episode.ended == Stopped(None, False, None), result
    record = {"problems": [], "notes": []}
    classify(record, result, "")
    assert record["valid"] is False and record["problems"][0].startswith("void, world_gone: "), record
    before = episode.ended.start_error("")  # before it was ready: a start the machine failed, played again
    assert isinstance(before, MachineUnready) and before.failure == "world_gone"
    said["state"] = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?"
    assert docker_cli.state("rtb-world-0") is None


# ---------------------------------------------------------------- host_stalled
def stall_lines(late: dict[int, tuple[float, int]] | None = None, missing=(), throttled=(), upto: int = 21) -> list[dict]:
    """The canary's lines (canary.py), one at the end of each second: its latest wake-up there 0.2 ms on CPU 3, but for
    `late[second] = (ms, cpu)`; no line for the seconds in `missing`; its own cgroup throttled in those in `throttled`."""
    lines = []
    for t in range(upto):
        if t in missing:
            continue
        ms, cpu = (late or {}).get(t, (0.2, 3))
        lines.append({"t": T0_WALL_S + t + 1.0, "from": T0_WALL_S + t, "class": "FIFO", "late_us": round(ms * 1000),
                      "cpu": cpu, "at": T0_WALL_S + t + 0.5, "max_us": [100, round(ms * 1000)], "mean_us": 40.0,
                      **({"throttled": 2} if t in throttled else {})})
    return lines


def test_a_late_canary_with_no_rtb_cgroup_waiting_voids_the_run_as_the_machines_stall_and_with_one_waiting_does_not() -> None:
    healthy = gate.judge(report(), ROBOT, READY_NS, canary=stall_lines())
    assert healthy["void"] is None and healthy["worst"]["canary_ms"] == 0.2, healthy
    assert healthy["canary"] == {"class": "FIFO", "lines": 21}, healthy
    stalled = gate.judge(report(), ROBOT, READY_NS, canary=stall_lines({13: (212.0, 7)}))
    void = stalled["void"]
    assert void["failure"] == "host_stalled" and void["t_s"] == pytest.approx(2.6), stalled  # second 13, from 10.4
    assert "the stall canary on CPU 7 woke 212 ms late" in void["why"] and "run it again" in void["why"], void
    assert stalled["worst"]["canary_ms"] == 212.0, stalled
    # at the line it is a stall; just under it, the machine's ordinary lateness
    assert gate.judge(report(), ROBOT, READY_NS, canary=stall_lines({13: (gate.STALL_MS, 7)}))["void"] is not None
    assert gate.judge(report(), ROBOT, READY_NS, canary=stall_lines({13: (gate.STALL_MS - 0.1, 7)}))["void"] is None
    # a stall in the boot's seconds is the boot's
    assert gate.judge(report(), ROBOT, READY_NS, canary=stall_lines({9: (400.0, 7)}))["void"] is None
    # an RTB cgroup waiting for a CPU in that second or the one before: not the machine's by this rule, whoever's it is
    late = stall_lines({13: (212.0, 7)})
    for waiting in ({"robot_cpu": robot_cpu({12: 45.0})}, {"agent_cpu": robot_cpu({13: 45.0})}):
        assert gate.judge(report(), ROBOT, READY_NS, canary=late, **waiting)["void"] is None, waiting
    assert gate.judge(report(row(13, stall=60.0)), ROBOT, READY_NS, canary=late)["void"] is None  # the world's own wait
    assert gate.judge(report(), ROBOT, READY_NS, canary=late, agent_cpu=robot_cpu({13: 29.0}))["void"] is not None
    # a line whose own cgroup was held to its quota judges nothing: its lateness may be its quota's
    assert gate.judge(report(), ROBOT, READY_NS, canary=stall_lines({13: (212.0, 7)}, throttled=(13,)))["void"] is None


def test_a_robots_symptom_beside_a_stall_is_the_machines_and_one_the_canary_did_not_see_is_unseen() -> None:
    """The robot's symptoms are judged at their onset as before: with the canary's stall there or the second before, the
    host did it; where the canary wrote no line for either second, the gate cannot say the host was healthy."""
    slow = report(row(14, loop=30))  # a login's robot: on a healthy host a slow loop is the solver's
    assert gate.judge(slow, ROBOT, READY_NS, canary=stall_lines())["scored"][0]["failure"] == "loop_slow"
    beside = gate.judge(slow, ROBOT, READY_NS, canary=stall_lines({13: (80.0, 2)}))
    assert [beside["void"]["failure"], beside["scored"]] == ["host_stalled", []], beside  # the stall's second comes first
    in_boot = gate.judge(report(row(11, loop=30)), ROBOT, READY_NS, canary=stall_lines({10: (80.0, 2)}))
    assert in_boot["void"]["failure"] == "loop_slow" and "with the host stalled: CPU 2's canary woke 80 ms late" in in_boot["void"]["why"]
    unseen = gate.judge(slow, ROBOT, READY_NS, canary=stall_lines(missing=(13, 14)))
    assert unseen["void"]["failure"] == gate.UNSEEN and "stall canary wrote no line" in unseen["void"]["why"], unseen
    assert gate.judge(slow, ROBOT, READY_NS, canary=stall_lines(missing=(14,)))["void"] is None  # the second before is enough
    never = gate.judge(slow, ROBOT, READY_NS, canary=[{"t": T0_WALL_S, "missing": "no canary thread could run: EPERM"}])
    assert never["void"]["failure"] == gate.UNSEEN and never["canary"] == {"missing": "no canary thread could run: EPERM"}, never
    assert gate.judge(report(), ROBOT, READY_NS, canary=[])["void"] is None  # with no symptom there is nothing to judge


def test_a_stall_beside_a_symptom_is_the_machines_though_the_solver_filled_its_own_quota() -> None:
    """A solver at its own CPU quota waits for a CPU all the time, which hid the machine's stall: the symptom the stall
    caused was scored as the solver's. Beside a symptom, a stall counts whoever was waiting, where every thread of the
    canary ran in SCHED_FIFO (its `main` too), which no solver's load makes late (canary.py's text). A canary that may
    wait behind a load, in the fair class or with its main thread there, keeps the rule as it was."""
    slow, busy = report(row(14, loop=30)), robot_cpu({13: 45.0, 14: 45.0})  # 45 ms held to its quota in each
    stall = stall_lines({14: (80.0, 2)})
    for solver in ({"agent_cpu": busy}, {"robot_cpu": busy}):
        judged = gate.judge(slow, ROBOT, READY_NS, canary=[{**line, "main": "FIFO"} for line in stall], **solver)
        assert judged["scored"] == [] and judged["void"]["failure"] == "loop_slow", judged
        assert "CPU 2's canary woke 80 ms late" in judged["void"]["why"] and judged["void"]["cause"] == "host", judged
        for less in ({}, {"main": "fair"}, {"main": "fair", "class": "fair"}, {"main": "FIFO", "class": "fair"},
                     {"main": "FIFO", "throttled": 1}):
            kept = gate.judge(slow, ROBOT, READY_NS, canary=[{**line, **less} for line in stall], **solver)
            assert kept["void"] is None and [s["failure"] for s in kept["scored"]] == ["loop_slow"], (less, kept)
        # with no symptom, a stall beside a load is still no void
        assert gate.judge(report(), ROBOT, READY_NS, canary=[{**line, "main": "FIFO"} for line in stall],
                          **solver)["void"] is None
    short = [{**line, "main": "FIFO"} for line in stall_lines({14: (gate.STALL_MS - 0.1, 2)})]
    assert gate.judge(slow, ROBOT, READY_NS, canary=short, agent_cpu=busy)["scored"], "under the line it is no stall"


def test_the_canarys_main_thread_takes_its_class_before_any_of_its_threads_and_each_line_says_it(tmp_path, monkeypatch) -> None:
    """The main thread shares the interpreter's lock with the threads that time themselves, so it must not be one that a
    load can hold off its CPU with the lock in hand: it asks for SCHED_FIFO first, one priority under theirs. The
    kernel's call is stood in for (a test has no rtprio limit)."""
    asked: list[tuple[bool, int]] = []

    def take(pid: int, policy: int, param) -> None:
        asked.append((threading.current_thread() is me, param.sched_priority))

    me = threading.current_thread()
    monkeypatch.setattr(canary.os, "sched_setscheduler", take)
    monkeypatch.setattr(canary, "LOOK_S", 0.1)
    out = tmp_path / canary.OUT
    assert canary.watch(str(out), 0.15) == 0
    assert asked[0] == (True, canary.PRIORITY - 1) and set(asked[1:]) == {(False, canary.PRIORITY)}, asked
    lines = [json.loads(s) for s in out.read_text(encoding="ascii").splitlines()]
    assert lines and all((line["class"], line["main"]) == ("FIFO", "FIFO") for line in lines), lines


def _hold_the_lock(ms: float) -> None:
    """Keep the interpreter's lock for `ms` at the least, whatever the machine is doing: C's own sleep, called by a
    `PyDLL`, which (unlike a `CDLL`) keeps the lock through the call. A hold made of work is as long as the core it lands
    on makes it: sized by one timing with 18 workers on the machine, 50 ms came out as 16 (30 November 2026)."""
    ctypes.PyDLL(None).usleep(round(ms * 1000))


@pytest.mark.xdist_group("realtime")
def test_the_canarys_own_threads_see_a_stall_of_their_process_and_the_gate_voids_it(tmp_path, monkeypatch) -> None:
    """The real canary, in this process: a thread on each CPU, each timing its wake-ups (the fair class here: a test has
    no rtprio limit), and a line each LOOK_S. Held off their CPUs together, as a stopped process or a stalled machine
    holds them (here by one call that keeps the interpreter's lock for a while), their next wake-up is late by about
    that long, the line says so, and the gate voids that second and none before it."""
    monkeypatch.setattr(canary, "LOOK_S", 0.25)
    out = tmp_path / canary.OUT
    watching = threading.Thread(target=canary.watch, args=(str(out), 1.1), daemon=True)
    t0 = time.time()
    watching.start()
    time.sleep(0.55)  # two quiet lines first
    began = time.monotonic()
    _hold_the_lock(150)  # every canary thread waits for it
    held_ms = (time.monotonic() - began) * 1000
    watching.join(5.0)
    lines = [json.loads(s) for s in out.read_text(encoding="ascii").splitlines()]
    assert len(lines) >= 3 and lines[0]["class"] in ("FIFO", "fair") and len(lines[0]["cpus"]) >= 1, lines
    assert all(len(line["max_us"]) == len(lines[0]["cpus"]) for line in lines), lines
    quiet, worst = lines[0], max(lines, key=lambda line: line["late_us"])
    assert held_ms > 3 * gate.STALL_MS, held_ms  # the hold was a stall by the gate's line, or the test shows nothing
    assert quiet["mean_us"] is not None and 0.5 * held_ms <= worst["late_us"] / 1000 <= 3 * held_ms + 100, (quiet, worst, held_ms)
    seconds = [[t, 2.0, 0.5, [], 60, 1.0, 0.01, [50, 50], 0, 1.0, 0, 5.0] for t in range(-2, 3)]
    made = {"seconds": seconds, "exits": {}, "exit_s": {}, "t0_wall_ns": round(t0 * 1e9)}
    verdict = gate.judge(made, ROBOT, -1_500_000_000, canary=lines)  # judged from the second the canary started in
    assert verdict["void"]["failure"] == "host_stalled" and verdict["void"]["t_s"] >= 1.5, verdict
    assert verdict["worst"]["canary_ms"] == worst["late_us"] / 1000, verdict


@pytest.mark.xdist_group("realtime")
def test_the_canary_counts_no_lateness_of_its_own_start(tmp_path, monkeypatch) -> None:
    """The canary's threads start one after another, each waiting for the interpreter's lock behind the others' starts:
    a thread that took its first deadline as it started read the wait as lateness, and in a stack held to the
    sampler's quota the first line read 80 ms late on every CPU in 2 of 8 starts (29 November 2026). Each takes its
    first deadline once all have started, so a start held up (here the first three held 2.5 times the gate's line each,
    by C code that keeps the lock) is no lateness."""
    monkeypatch.setattr(canary, "LOOK_S", 0.25)
    start, held = canary.Watch.start, []

    def slow_start(self) -> None:
        start(self)
        if len(held) < 3:
            began = time.monotonic()
            _hold_the_lock(2.5 * gate.STALL_MS)
            held.append((time.monotonic() - began) * 1000)

    monkeypatch.setattr(canary.Watch, "start", slow_start)
    out = tmp_path / canary.OUT
    canary.watch(str(out), 0.3)
    first = json.loads(out.read_text(encoding="ascii").splitlines()[0])
    assert min(held) > gate.STALL_MS, held  # each hold a stall by the gate's line, or the test shows nothing
    assert first["late_us"] / 1000 < min(held) / 2, (first, held)


# ---------------------------------------------------------------- the solver's compute, in the record
BURN = "import time\nend = time.monotonic() + 0.45\nwhile time.monotonic() < end:\n    pass\n"

