"""A run its host voided (`plant.gate.void`, rtb/hosts/realtime/gate.py) is never judged as if it counted, and a reference on
the wall's clock is compared within its kit's band: stand-in results and plants, no world or robot run.

- Where a run must count (a test, a baseline: `run_episode(counted=True)`, `refuse_void`), a void one raises `RunVoid` by
  name; a run that counts comes back as it is. A trial's own path asks for nothing of the kind: its result keeps the void,
  and the record is invalid by it (rtb/trial/classify.py).
- A void run is run again, VOID_TRIES in all, and only when every one voids does it fail, naming each: in process
  (`until_counted`), and a world-lane item (its report row's `void`, which tests/conftest.py writes). The lane's runs
  are tests/test_world_lane.py's, and a baseline's tests/test_recording.py's.
- `rtb dev play` and `rtb dev gates`, of a lone solver's case and of a match, here and in the world lane, exit 2 with nothing
  judged when every run voids, and never 1, a failure of the solver's (rtb/verdict.py).
- A lockstep robot's reference matches its baseline's time within 0.1 s; a robot on the real-time host's within its kit's
  `Realtime.time_band_s`, and the failure says the band and where it comes from (`baselines.compare`).

Its wire imports the Pupper's kit, and with it MuJoCo, so the file is a `mujoco` one.
"""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest

import conftest
import rtb.hosts.realtime as realtime_host
from rtb.core.agents import DoNothing
from rtb.core.case import load_case
from rtb.core.runner import VOID_TRIES, RunVoid, refuse_void, run_episode, until_counted
from rtb.core.world import REPO
from rtb.fake.plant import KinematicPlant
from rtb.hosts.realtime import lane
from rtb.kits.wire import realtime
from rtb.trial.classify import classify
from rtb.testing import baselines, world_lane

FIX = Path(__file__).parent / "fixtures"
LATE = {"failure": "world_late", "t_s": 1.382, "why": "the world was 75.07 ms late, past the 75 ms limit", "seconds": 1}
WORST = {"lag_ms": 75.07, "stall_ms": 20.2, "clock_step_ms": 1.4, "loop_hz": 480, "late_run": 0}


class _Gated(KinematicPlant):
    """The fake plant, with a real-time host's verdict on its run (`Plant.report`)."""

    def __init__(self, void):
        super().__init__()
        self.void = void

    def report(self, robot: str = "robot") -> dict:
        return {"gate": {"void": self.void, "scored": [], "judged_s": 3, "worst": WORST}}


@pytest.mark.contract
def test_a_void_run_raises_where_a_run_must_count_and_the_batch_path_records_it_as_invalid():
    case = load_case(FIX / "f01.yaml")
    with pytest.raises(RunVoid) as raised:
        run_episode(_Gated(LATE), case, 0, DoNothing(), counted=True)
    (void,) = raised.value.voids
    assert void["failure"] == "world_late" and void["worst"] == WORST and void["seed"] == 0, void
    assert "world_late at 1.382 s" in str(raised.value), raised.value
    counted = run_episode(_Gated(None), case, 0, DoNothing(), counted=True)
    assert counted["plant"]["gate"]["void"] is None and counted["status"] == "ok"
    assert refuse_void({"case": "f01"}) == {"case": "f01"}  # a lockstep run, with no gate, counts
    # a trial's own path: the result keeps the void, and the record is invalid by its name
    recorded = run_episode(_Gated(LATE), case, 0, DoNothing())
    record = {"problems": [], "notes": []}
    classify(record, {**recorded, "client_connected": True}, "")
    assert record["valid"] is False and any(p.startswith("void, world_late") for p in record["problems"]), record


@pytest.mark.contract
@pytest.mark.parametrize("where", ["here", "world lane"])
@pytest.mark.parametrize("cmd", ["play", "gates"])
@pytest.mark.parametrize("case", ["f01", "v01"])  # a lone solver's, and a match
def test_play_and_gates_have_no_verdict_when_every_run_voids_and_gates_run_a_void_one_again(case, cmd, where,
                                                                                           monkeypatch, capsys):
    from rtb import __main__ as cli

    one = threading.Lock()

    def container(image_, args, scratch, **kw):
        """The world lane's, its call made in this process by the container's entry, one at a time."""
        with one:
            monkeypatch.setattr(realtime_host, "WORLD_OUT", str(scratch))
            return subprocess.CompletedProcess(args, lane.main(args[args.index("call"):]), "", "")

    if where == "world lane":
        monkeypatch.setattr(lane, "unavailable", lambda robot: f"{robot} runs on the real-time host alone")
        monkeypatch.setattr(lane, "image", lambda robots: "rtb-world")
        monkeypatch.setattr(lane, "run", container)
    voids = iter(())

    def plants(case, **kw):
        return lambda **kw: _Gated(next(voids))

    monkeypatch.setattr("rtb.engines.plant_factory", plants)
    argv = ["dev", cmd, str(FIX / f"{case}.yaml"), "--no-save", *(["--limit-s", "1"] if cmd == "play" else [])]
    voids = iter([LATE] * 99)
    code = cli.main(argv)
    out, err = capsys.readouterr()
    assert code == 2 and "nothing is judged" in err and "world_late" in err, (code, out, err)
    if cmd == "gates":
        voids = iter([LATE, *[None] * 99])
        code = cli.main(argv)
        out, err = capsys.readouterr()
        assert code == 0 and json.loads(out)["gates_pass"] is True, (code, out, err)


@pytest.mark.contract
def test_a_void_run_is_run_again_and_fails_only_when_every_run_voids_naming_each():
    outcomes = iter([LATE, LATE, None])

    def run() -> dict:
        return refuse_void({"plant": {"gate": {"void": next(outcomes), "worst": WORST}}, "seed": 4})

    assert until_counted(run)["plant"]["gate"]["void"] is None
    outcomes = iter([LATE] * VOID_TRIES)
    with pytest.raises(RunVoid) as raised:
        until_counted(run)
    assert len(raised.value.voids) == VOID_TRIES, raised.value.voids


class _Report:
    def __init__(self):
        self.user_properties: list = []


class _Outcome:
    def __init__(self, report):
        self.report = report

    def get_result(self):
        return self.report


@pytest.mark.contract
def test_a_world_lane_item_that_failed_by_a_void_run_runs_again_and_fails_naming_every_void(monkeypatch):
    # the item's side, in the container: a test that raised RunVoid says so in its report row
    report = _Report()
    with pytest.raises(RunVoid) as excinfo:
        raise RunVoid([{**LATE, "seed": 0}])
    hook = conftest.pytest_runtest_makereport(None, type("Call", (), {"excinfo": excinfo})())
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(_Outcome(report))
    assert dict(report.user_properties)["run_void"] == [{**LATE, "seed": 0}], report.user_properties
    # the host's side: rows as the container's report gives them
    item = type("Item", (), {"nodeid": "tests/test_cases.py::test_x[h1-go-pupper-dev0]", "user_properties": [],
                             "get_closest_marker": lambda self, name: None})()  # no `linux`: a stack's item
    monkeypatch.setattr(world_lane, "item_robots", lambda item: {"pupper"})
    monkeypatch.setattr(world_lane, "item_match", lambda item: False)
    monkeypatch.setattr(lane, "image", lambda robots: "rtb-world")
    done = type("Proc", (), {"stdout": "", "stderr": "", "returncode": 0})()

    def runs(*outcomes):
        rows = iter(outcomes)
        seen = []

        def once(image_, item_, robots, match, docker_args):
            seen.append(1)
            outcome, void = next(rows)
            return done, [{"nodeid": item.nodeid, "when": "call", "outcome": outcome, "void": void}]
        monkeypatch.setattr(world_lane, "_item_once", once)
        return seen

    seen = runs(("failed", [LATE]), ("failed", [LATE]), ("passed", None))
    world_lane.run_item(item)
    assert len(seen) == 3
    assert dict(item.user_properties)["world_voids"] == [LATE, LATE]
    seen = runs(*[("failed", [{**LATE, "t_s": float(n)}]) for n in range(VOID_TRIES)])
    with pytest.raises(pytest.fail.Exception) as failed:
        world_lane.run_item(item)
    assert len(seen) == VOID_TRIES and all(f"\"t_s\": {float(n)}" in str(failed.value) for n in range(VOID_TRIES)), failed.value
    seen = runs(("failed", None), ("passed", None))  # a failure of its own is the item's, at once
    with pytest.raises(pytest.fail.Exception):
        world_lane.run_item(item)
    assert len(seen) == 1


@pytest.mark.contract
def test_a_real_time_robots_reference_time_is_compared_within_its_kits_band_and_a_lockstep_ones_exactly():
    band = realtime("pupper").time_band_s
    assert band == 1.0

    def problems(robot: str, t: float) -> list[str]:
        base = {"case": "h1-go", "robot": robot, "seeds": {"0": {"success": True, "time_to_success_s": 30.0, "contacts": 0,
                                                                "near_misses": 0, "static_bumps": 0, "falls": 0}}}
        safety = {k: [] for k in baselines.COUNTS}
        return baselines.compare([{"seed": 0, "robot": robot, "success": True, "time_to_success_s": t, "safety": safety}], base)

    assert problems("pupper", 30.0 + band) == [] and problems("pupper", 30.0 - band) == []
    (said,) = problems("pupper", 30.0 + band + 0.05)
    assert f"±{band:g} s" in said and "time_band_s" in said and "rtb/robots/pupper/wire.py" in said, said
    (said,) = problems("crazyflie", 30.15)  # a lockstep robot keeps MuJoCo's exact repeat
    assert "±0.1 s" in said and "repeats exactly" in said, said
    assert json.dumps(realtime("pupper").to_json())  # the band travels in the world's config


@pytest.mark.contract
def test_a_task_whose_reruns_spread_wider_is_compared_within_its_kits_band_for_it_and_every_other_case_within_the_kits(
        monkeypatch, tmp_path):
    """LeKiwi's carry and push reruns spread seconds on the wall's clock (rtb/robots/lekiwi/realtime.py's TASK_BANDS_S):
    a case of such a task is compared within the kit's band for it, every other case within `Realtime.time_band_s`. The
    task is the case's category, whatever its id ends with (h1-push-b would be a Push, h2-carry-dock a Carry then a
    Dock). In a case of several tasks each task's time has its own band, and the whole's is theirs together: the Carry's
    reruns' 30 s is no room for the Dock after it. A band for a task is wider than the kit's and names a task the robot
    has a case of. A kit without such bands compares every case within its own band."""
    from rtb.core.pairs import shipped
    from rtb.kits.wire import task_bands

    kit, by_task = realtime("lekiwi").time_band_s, task_bands("lekiwi")
    assert {"carry", "push"} <= set(by_task)
    tasks = {task for p, r in shipped() if r == "lekiwi" for task in load_case(p).category}
    assert all(task in tasks and band > kit for task, band in by_task.items()), (by_task, kit)

    def problems(case: str, t: float, parts=(), was=()) -> list[str]:
        base = {"case": case, "robot": "lekiwi", "seeds": {"0": {"success": True, "time_to_success_s": 50.0, "contacts": 0,
                                                                "near_misses": 0, "static_bumps": 0, "falls": 0}}}
        if parts:
            base["seeds"]["0"]["parts_s"] = list(was)
        safety = {k: [] for k in baselines.COUNTS}
        return baselines.compare([{"seed": 0, "robot": "lekiwi", "success": True, "time_to_success_s": t, "safety": safety,
                                   "tasks": [{"time_s": part} for part in parts]}], base)

    carry = by_task["carry"]
    assert problems("h1-carry", 50.0 + carry) == [] and problems("d1-carry", 50.0 - carry) == []
    (said,) = problems("o1-carry", 50.0 + carry + 0.05)
    assert f"±{carry:g} s" in said and "for carry" in said and "TASK_BANDS_S" in said, said
    (said,) = problems("h1-go", 50.0 + kit + 0.05)  # go keeps the kit's band
    assert f"±{kit:g} s" in said and "time_band_s" in said, said
    # none of these ships: a variant, whose id ends with its letter, and a chain, whose id ends with its last task
    (tmp_path / "h1-push-b.yaml").write_text((REPO / "cases" / "h1-push.yaml").read_text(encoding="utf-8").replace(
        "id: h1-push", "id: h1-push-b"), encoding="utf-8")
    (tmp_path / "h2-carry-dock.yaml").write_text(
        "{id: h2-carry-dock, world: house, robot: {name: lekiwi, spawn: living_e, yaw: 3.14}, "
        "tasks: ['carry:red_cup>kitchen', dock]}", encoding="utf-8")
    monkeypatch.setattr(baselines, "CASES", tmp_path)
    push = by_task["push"]
    assert problems("h1-push-b", 50.0 + push) == [] != problems("h1-push-b", 50.0 + push + 0.05)
    chain, was = "h2-carry-dock", (40.0, 10.0)
    assert problems(chain, 50.0 + carry + kit, (40.0 + carry, 10.0 + kit), was) == []
    assert problems(chain, 50.0 - carry, (40.0 - carry, 10.0), was) == []
    (said,) = problems(chain, 50.0 + carry + kit + 0.05, (40.0 + carry, 10.0 + kit), was)
    assert f"±{carry + kit:g} s" in said and "for carry" in said and "time_band_s" in said, said
    (said,) = problems(chain, 50.0 + 3.0, (40.0, 13.0), was)
    assert f"task 2 (dock) 13.0 s, baseline 10.0 s (allowed ±{kit:g} s" in said, said
    for robot in ("turtlebot3", "pupper"):  # no task bands: every case is the kit's band
        assert task_bands(robot) == {}
        assert {baselines.time_band(robot, load_case(p).category) for p, r in shipped() if r == robot} == {
            baselines.time_band(robot)}


@pytest.mark.contract
def test_the_microducks_band_is_a_share_of_its_baselines_own_time_and_no_other_robots_band_moves():
    """The Microduck's reruns spread with the time it walks (rtb/robots/microduck/kit.py's TIME_BAND_REL, 22%: 2.5 x the
    worst relative difference of 12 reruns, 7.2 / 83.35): a 300 s case is compared within 66 s of its baseline's time, a
    45 s case within 9.9 s, and the failure says the share and the time it was taken of. The Burger's, LeKiwi's (its
    tasks' too) and the Pupper's bands stay absolute whatever the baseline's time, and a lockstep robot's stays
    0.1 s."""
    kit = realtime("microduck")
    assert kit.time_band_rel == 0.22 and kit.time_band_s is None
    assert baselines.time_band("microduck", ["cover"], 300.0)[0] == pytest.approx(66.0)
    assert baselines.time_band("microduck", ["go"], 45.0)[0] == pytest.approx(9.9)
    assert baselines.time_band("microduck", ["dock"], None)[0] == 0.0  # no time to take a share of

    def problems(robot: str, case: str, base_t: float, t: float) -> list[str]:
        base = {"case": case, "robot": robot, "seeds": {"0": {"success": True, "time_to_success_s": base_t, "contacts": 0,
                                                             "near_misses": 0, "static_bumps": 0, "falls": 0}}}
        safety = {k: [] for k in baselines.COUNTS}
        return baselines.compare([{"seed": 0, "robot": robot, "success": True, "time_to_success_s": t, "safety": safety}], base)

    assert problems("microduck", "h1-cover", 300.0, 300.0 + 66.0) == []
    assert problems("microduck", "h1-cover", 300.0, 300.0 - 66.0) == []
    (said,) = problems("microduck", "h1-cover", 300.0, 300.0 + 66.05)
    assert "±66 s" in said and "22% of the baseline's time (300 s)" in said and "time_band_rel" in said, said
    assert problems("microduck", "h1-go", 45.0, 45.0 + 9.9) == []
    (said,) = problems("microduck", "h1-go", 45.0, 45.0 + 9.95)
    assert "±9.9 s" in said and "(45 s)" in said, said
    absolute = {"turtlebot3": 1.7, "lekiwi": 0.5, "pupper": 1.0, "crazyflie": 0.1}  # the bands before the Microduck's
    for robot, band in absolute.items():
        assert baselines.time_band(robot, ["go"], 45.0)[0] == baselines.time_band(robot, ["go"], 300.0)[0] == band
    assert baselines.time_band("lekiwi", ["carry"], 300.0)[0] == 29.8  # its task bands, TASK_BANDS_S
    assert baselines.time_band("lekiwi", ["push"], 40.0)[0] == 3.9
    assert json.dumps(kit.to_json()) and type(kit).from_json(kit.to_json()).time_band_rel == 0.22
