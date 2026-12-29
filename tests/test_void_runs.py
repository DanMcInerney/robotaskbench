"""A run that its host voided (`plant.gate.void`, rtb/hosts/realtime/gate.py) is never judged as if it counted. Where a
run must count, it is made again, VOID_TRIES in all, and fails only when each one voids. The world lane's own runs are
tests/test_world_lane.py's."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import conftest
import pytest
import world_lane

import rtb.hosts.realtime as realtime_host
from rtb import __main__ as cli
from rtb.core.agents import DoNothing
from rtb.core.case import load_case
from rtb.core.runner import VOID_TRIES, RunVoid, refuse_void, run_episode, until_counted
from rtb.fake.plant import KinematicPlant
from rtb.trial import lane
from rtb.trial.classify import classify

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


def test_a_void_run_raises_where_a_run_must_count_and_is_invalid_in_a_trials_record():
    case = load_case(FIX / "f01.yaml")
    with pytest.raises(RunVoid) as raised:
        run_episode(_Gated(LATE), case, 0, DoNothing(), counted=True)
    (void,) = raised.value.voids
    assert void["failure"] == "world_late" and void["worst"] == WORST and void["seed"] == 0, void
    assert "world_late at 1.382 s" in str(raised.value), raised.value
    counted = run_episode(_Gated(None), case, 0, DoNothing(), counted=True)
    assert counted["plant"]["gate"]["void"] is None and counted["status"] == "ok"
    assert refuse_void({"case": "f01"}) == {"case": "f01"}  # a lockstep run has no gate
    recorded = run_episode(_Gated(LATE), case, 0, DoNothing())
    record = {"problems": [], "notes": []}
    classify(record, {**recorded, "client_connected": True}, "")
    assert record["valid"] is False and any(p.startswith("void, world_late") for p in record["problems"]), record


@pytest.mark.parametrize("where", ["here", "world lane"])
@pytest.mark.parametrize("cmd", ["play", "gates"])
@pytest.mark.parametrize("case", ["f01", "v01"])  # a lone solver's, and a match
def test_play_and_gates_have_no_verdict_when_every_run_voids_and_gates_run_a_void_one_again(case, cmd, where,
                                                                                           monkeypatch, capsys):
    """Exit 2, and never 1, which is a failure of the solver's."""
    one = threading.Lock()

    def container(image_, args, scratch, **kw):
        """The world lane's, its call made in this process, one at a time."""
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


def test_a_void_run_is_run_again_and_fails_only_when_every_run_voids_naming_each():
    outcomes = iter([LATE, LATE, None])

    def run() -> dict:
        return refuse_void({"plant": {"gate": {"void": next(outcomes), "worst": WORST}}, "seed": 4})

    assert until_counted(run)["plant"]["gate"]["void"] is None
    outcomes = iter([LATE] * VOID_TRIES)
    with pytest.raises(RunVoid) as raised:
        until_counted(run)
    assert len(raised.value.voids) == VOID_TRIES, raised.value.voids


def test_a_world_lane_item_that_failed_by_a_void_run_runs_again_and_fails_naming_every_void(monkeypatch):
    # in the container, a test that raised RunVoid says so in its report's row
    report = SimpleNamespace(user_properties=[])
    with pytest.raises(RunVoid) as excinfo:
        raise RunVoid([{**LATE, "seed": 0}])
    hook = conftest.pytest_runtest_makereport(None, SimpleNamespace(excinfo=excinfo))
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(SimpleNamespace(get_result=lambda: report))
    assert dict(report.user_properties)["run_void"] == [{**LATE, "seed": 0}]

    # here, by those rows
    item = SimpleNamespace(nodeid="tests/test_cases.py::test_x[h1-go-microduck-dev0]", user_properties=[],
                           callspec=SimpleNamespace(params={"robot": "microduck"}),
                           get_closest_marker=lambda name: None)
    monkeypatch.setattr(lane, "image", lambda robots: "rtb-world")

    def runs(*rows) -> None:
        """The item run in a container for each row, its outcome and void."""
        left = iter(rows)

        def container(image, args, scratch, **kw):
            outcome, void = next(left)
            row = {"nodeid": item.nodeid, "when": "call", "outcome": outcome, "void": void}
            (scratch / "report.json").write_text(json.dumps([row]), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")

        monkeypatch.setattr(lane, "run", container)
        try:
            world_lane.run_item(item)
        finally:
            assert next(left, None) is None, "it stopped before the rest"

    runs(("failed", [LATE]), ("failed", [LATE]), ("passed", None))
    assert dict(item.user_properties)["world_voids"] == [LATE, LATE]
    with pytest.raises(pytest.fail.Exception) as failed:
        runs(*[("failed", [{**LATE, "t_s": float(n)}]) for n in range(VOID_TRIES)])
    assert all(f"\"t_s\": {float(n)}" in str(failed.value) for n in range(VOID_TRIES)), failed.value
    with pytest.raises(pytest.fail.Exception):
        runs(("failed", None))  # a failure of its own is the item's, at once
