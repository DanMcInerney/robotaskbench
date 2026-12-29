"""`rtb run` end to end (rtb/bench/run.py, playing.py, report.py): a bench file's trials played by this machine, and its
report. Stood in for: each trial's play (rtb/trial/play.py: a record made at once), what the machine checks of its own
setup and images, and Docker's answers about a solver's image. The keeper is the test's own (tests/conftest.py's
`keeper_here`), and everything else is the run's: what starts when, its folder and its report. Each run takes about a
second."""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from pathlib import Path

import pytest

import rtb
from rtb.__main__ import main
from rtb.bench import playing
from rtb.bench import run as RUN
from rtb.box import solver as box
from rtb.core import stopping
from rtb.keeper import client as keeper
from rtb.trial import play as P

W01 = "tests/fixtures/w01.yaml"


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """The run's clocks at a test's pace, and nothing of the machine's own setup asked: it is fit, and no GPU of its is
    known to be too small for a camera (a test about that says how its GPU is)."""
    monkeypatch.setattr(playing, "LOOK_S", 0.1)
    monkeypatch.setattr(RUN, "LOOK_S", 0.05)
    monkeypatch.setattr(RUN, "AGAIN_S", 0.1)
    monkeypatch.setattr(box, "version", lambda solver: f"{solver.image}@sha256:0")
    from rtb.install import doctor
    from rtb.render import health
    from rtb.trial import trial as T

    monkeypatch.setattr(health, "gpu_state", lambda smi=0: None)
    monkeypatch.setattr(doctor, "built_images", lambda: set())
    monkeypatch.setattr(doctor, "ready", lambda built, robots, worlds=None: {robot: [] for robot in robots})
    monkeypatch.setattr(T, "build", lambda *a, **k: None)


def record(case, robot: str, seed: int, player, *, success: bool = True, usd: float | None = None,
           void: str | None = None) -> dict:
    """A trial's record as `play` makes one (rtb/trial/play.py): its result succeeded in 20 s and the seed's tenths,
    or failed, or is void for `void` (the machine's fault: rtb/core/voids.py)."""
    result = {"success": success, "time_to_success_s": 20.0 + seed / 10 if success else None,
              "score": {"value": 1.0 if success else 0.0}, "safety": {}, "first_motion_t": 0.5,
              "cost": {"usd": usd or 0.0, "source": "reported" if usd is not None else "none"}}
    if void:
        result["void"] = {"failure": void, "why": "the machine fell behind"}
    return {"config": {"name": P.player_name(player)}, "player": P.player_name(player), "case": Path(str(case)).stem,
            "robot": robot, "seed": seed, "valid": void is None, "notes": [], "metrics": {}, "result": result,
            "problems": [] if void is None else [f"the run is void: {void}"]}


class Plays:
    """Each trial's play stood in for (`play`): `how(call)` says how each ends, given the call's number from 0 and its
    arguments; every call is kept (`calls`: (case, robot, seed))."""

    def __init__(self, monkeypatch, how=lambda n, case, robot, seed, player: record(case, robot, seed, player)):
        self.calls: list[tuple[str, str, int]] = []
        self.lock = threading.Lock()
        self.how = how
        monkeypatch.setattr(P, "play", self.play)

    def play(self, case, seed, players, out_dir, *, robot=None, camera=None, run=None):
        out_dir = Path(out_dir)
        began(out_dir, run)
        with self.lock:
            n = len(self.calls)
            self.calls.append((Path(str(case)).stem, robot or "match", seed))
        if robot is not None:
            made = self.how(n, case, robot, seed, players["robot"])
        else:
            made = {"match": True, "case": Path(str(case)).stem, "seed": seed, "valid": True, "problems": [], "notes": [],
                    "sides": {side: {"player": P.player_name(p)} for side, p in players.items()},
                    "result": {"outcome": "draw", "decided_by": "no_success", "sides": {"a": {}, "b": {}}}}
        P.write_record(made, out_dir)
        return made


def began(out_dir: Path, run: dict | None) -> None:
    """What a play writes in its trial's folder before its record (rtb/record): its `trial.json`, here the run's word
    for it alone, and the world's trace."""
    (out_dir / "world").mkdir(parents=True, exist_ok=True)
    (out_dir / "trial.json").write_text(json.dumps({"run": run}), encoding="utf-8")
    (out_dir / "world" / "trace.jsonl").write_text(json.dumps({"t": 0.0}) + "\n", encoding="utf-8")


def bench(*entries: dict, robots=("turtlebot3",), **more) -> dict:
    return {"name": "errands", "robots": list(robots), "trials": list(entries), **more}


def folders(out: Path) -> set[str]:
    return {p.name for p in out.iterdir() if p.is_dir() and p.name != "voids"}


def test_a_run_plays_every_trial_of_its_file_and_reports_it(monkeypatch, tmp_path, capsys):
    """`rtb run FILE --solver house` on this machine: each lone trial on each robot and seed, the N/A one planned and
    never played, a match in both orders. Each trial's folder holds what its play left, its `trial.json` with the run's
    word for the trial and its try, and the N/A one's record; report.md is printed, and report.json, report.md, the JUnit file and run.json written. 3 of 4 lone trials succeeded, which
    meets a pass mark of 0.75: exit 0."""
    plays = Plays(monkeypatch, lambda n, case, robot, seed, player: record(
        case, robot, seed, player, success=(robot, seed) != ("turtlebot3", 1)))
    path = tmp_path / "errands.yaml"
    path.write_text(json.dumps(bench({"case": W01, "seeds": [0, 1]}, {"case": "h1-carry", "robots": ["turtlebot3"],
                                                                       "seeds": [0]},
                                     {"match": "hv-balloon", "seeds": [0]}, robots=["turtlebot3", "lekiwi"],
                                     pass_mark=0.75)), encoding="utf-8")
    out = tmp_path / "run"
    assert main(["run", str(path), "--solver", "house", "--out", str(out), "--junit", str(tmp_path / "j.xml")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("# errands\n\nPassed: 3 of 4 lone trials succeeded (1 N/A); the pass mark is 0.75")
    lone = [f"1-w01-{robot}-seed{seed}" for robot in ("turtlebot3", "lekiwi") for seed in (0, 1)]
    matches = [f"3-hv-balloon-seed0-{a}-vs-{b}" for a, b in (("solver", "house-reference"),
                                                              ("house-reference", "solver"))]
    na = ["2-h1-carry-turtlebot3-seed0"]  # it has no arm
    assert folders(out) == {*lone, *matches, *na}
    assert sorted(plays.calls) == sorted([("w01", robot, seed) for robot in ("turtlebot3", "lekiwi")
                                          for seed in (0, 1)] + [("hv-balloon", "match", 0)] * 2)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert (report["verdict"], report["code"], report["solver"]) == ("passed", 0, "house:reference")
    rows = {r["id"]: r for r in report["trials"]}
    assert rows["1-w01-turtlebot3-seed1"]["outcome"] == "failed" and rows["1-w01-lekiwi-seed1"]["time_s"] == 20.1
    assert {rows[t]["outcome"] for t in na} == {"n/a"} and {rows[t]["outcome"] for t in matches} == {"judged"}
    ran = json.loads((out / "run.json").read_text(encoding="utf-8"))
    kept = out / "1-w01-lekiwi-seed0"
    said = json.loads((kept / "trial.json").read_text(encoding="utf-8"))["run"]
    assert said == {"id": ran["run"], "trial": "1-w01-lekiwi-seed0", "try": 1, "bench": ran["bench"]}, said
    assert (kept / "world" / "trace.jsonl").is_file() and (kept / "result.json").is_file()
    assert "carry" in json.loads((out / na[0] / "result.json").read_text(encoding="utf-8"))["result"]["reasons"][0]
    assert {t["state"] for t in ran["trials"]} == {"done"}
    junit = (tmp_path / "j.xml").read_text(encoding="utf-8")
    assert 'tests="7"' in junit and 'failures="1"' in junit and 'errors="0"' in junit and 'skipped="1"' in junit
    assert not list((out / "voids").iterdir())


def test_stop_on_void_stops_the_trials_under_way(monkeypatch, tmp_path):
    monkeypatch.setenv(keeper.MOST, "2")
    both = threading.Barrier(2, timeout=10)

    def how(n, case, robot, seed, player):
        both.wait()
        while n:
            stopping.sleep(0.05)
        return record(case, robot, seed, player, void="camera_late")

    plays = Plays(monkeypatch, how)
    said: list[str] = []
    ran = rtb.run(bench({"case": W01, "seeds": [0, 1, 2]}), solver="house", out=tmp_path / "run", stop_on_void=True,
                  say=said.append)
    assert len(plays.calls) == 2 and "camera_late" in ran.stopped, said
    void, stopped = (next(t for t in ran.trials if t["seed"] == seed) for *_, seed in plays.calls)
    assert "camera_late" in void["why"] and "it was stopped" in stopped["why"], ran.trials
    assert not list((tmp_path / "run" / "voids").iterdir())


def test_a_void_try_is_played_again_and_kept_beside_the_record(monkeypatch, tmp_path):
    """The first try is void by the machine's fault: the run plays it again, and its report and run.json say the void try
    before it, whose folder is kept in voids/."""
    said: list[str] = []
    Plays(monkeypatch, lambda n, case, robot, seed, player: record(case, robot, seed, player,
                                                                  void=None if n else "world_lag"))
    ran = rtb.run(bench({"case": W01, "seeds": [0]}), solver="house", out=tmp_path / "run", say=said.append)
    assert ran.code == 0 and ran.passed, said
    (row,) = ran.trials
    assert row["outcome"] == "passed" and row["why"] == "succeeded in 20.0 s, score 1.0000 (after 1 void try)"
    assert json.loads((tmp_path / "run" / row["id"] / "trial.json").read_text(encoding="utf-8"))["run"]["try"] == 2
    (told,) = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))["trials"]
    assert [void["failure"] for void in told["void_tries"]] == ["world_lag"], told
    (void,) = (tmp_path / "run" / "voids").iterdir()
    assert void.name == "1-w01-turtlebot3-seed0.try1" and (void / "world" / "trace.jsonl").is_file()
    assert json.loads((void / "trial.json").read_text(encoding="utf-8"))["run"]["try"] == 1
    first_try = json.loads((void / "result.json").read_text(encoding="utf-8"))
    assert first_try["result"]["void"]["failure"] == "world_lag"
    final = json.loads((tmp_path / "run" / row["id"] / "result.json").read_text(encoding="utf-8"))
    assert (final["try"], final["void_tries"][0]["void"]["failure"]) == (2, "world_lag")


def test_a_trial_void_every_time_is_not_judged_and_ends_the_run(monkeypatch, tmp_path):
    plays = Plays(monkeypatch, lambda n, case, robot, seed, player: record(case, robot, seed, player, void="boot_failed"))
    ran = rtb.run(bench({"case": W01, "seeds": [0]}), solver="house", out=tmp_path / "run", say=lambda _: None)
    assert len(plays.calls) == RUN.VOID_TRIES and ran.code == 2 and ran.trials[0]["outcome"] == "not judged"


@pytest.mark.parametrize("ends", ["raises", "leaves no result"])
def test_a_try_with_no_verdict_is_played_again(monkeypatch, tmp_path, ends):
    """A world that crashed, or RTB's own error in playing it, says nothing of the solver: the trial is played again,
    and the failed try is kept."""
    def how(n, case, robot, seed, player):
        if n:
            return record(case, robot, seed, player)
        if ends == "raises":
            raise ConnectionRefusedError("the world is gone")
        made = {"player": P.player_name(player), "problems": [], "notes": []}
        P.classify(made, None, None, house=True)  # the world left nothing
        return made

    plays = Plays(monkeypatch, how)
    ran = rtb.run(bench({"case": W01, "seeds": [0]}), solver="house", out=tmp_path / "run", say=lambda _: None)
    assert len(plays.calls) == 2 and ran.code == 0
    (kept,) = (tmp_path / "run" / "voids").iterdir()
    assert json.loads((kept / "result.json").read_text(encoding="utf-8"))["result"]["void"]["failure"] == "no_verdict"


def test_a_spent_quota_ends_the_run_and_a_resume_plays_the_rest(monkeypatch, tmp_path):
    monkeypatch.setenv(keeper.MOST, "1")

    def how(n, case, robot, seed, player):
        return record(case, robot, seed, player, void="upstream_quota_exhausted" if n == 2 else None)

    plays, path = Plays(monkeypatch, how), tmp_path / "errands.yaml"
    path.write_text(json.dumps(bench({"case": W01, "seeds": [0, 1, 2, 3]}, solver="house")), encoding="utf-8")
    ran = rtb.run(path, out=tmp_path / "run", say=lambda _: None)
    assert ran.code == 2 and "--resume" in ran.drained
    assert [t["outcome"] for t in ran.trials] == ["passed", "passed", "not judged", "not judged"]
    again = rtb.run(tmp_path / "run", resume=True, say=lambda _: None)
    assert again.code == 0 and [t["outcome"] for t in again.trials] == ["passed"] * 4
    assert [seed for *_, seed in plays.calls] == [0, 1, 2, 2, 3]


def test_fewer_trials_run_once_the_provider_refuses_calls_and_none_is_played_twice(monkeypatch, tmp_path):
    """There is room for 2 trials, and the provider takes 1 at once and refuses the other a call."""
    from rtb.box.signals import SignalKind, SolverSignal

    monkeypatch.setenv(keeper.MOST, "2")
    calling = []

    def how(n, case, robot, seed, player):
        calling.append(n)
        time.sleep(0.05)
        if over := len(calling) > 1:
            box._ON_SIGNAL.get()(SolverSignal(SignalKind.RATE_LIMIT))  # as its solver's output is read
        time.sleep(0.1)
        calling.remove(n)
        return {**record(case, robot, seed, player), **({"upstream": {"kind": "rate_limit"}} if over else {})}

    plays = Plays(monkeypatch, how)
    said: list[str] = []
    ran = rtb.run(bench({"case": W01, "seeds": list(range(16))}), solver="house", out=tmp_path / "run", say=said.append)
    assert ran.code == 0 and len(plays.calls) == 16, said
    assert any("rate_limit" in line and "at once now" in line for line in said), said
    assert ran.report()["machine"]["rate_limit"]["at_once"] >= 1 and 2 <= sum("upstream" in t for t in ran.trials) < 16


def test_a_kind_of_trial_the_machine_could_never_hold_is_skipped_with_why_and_judged_by_no_one(monkeypatch, tmp_path):
    """This machine's keeper says it could never hold LeKiwi's trial: those are skipped, with why, the TurtleBot3's
    played, and the run has no verdict (exit 2): a trial it could not judge is no failure of the solver's."""
    holds = keeper.holds
    monkeypatch.setattr(keeper, "holds", lambda ask, beside=(), most=256: {
        "count": 0, "trials": 0, "why": None, "never": "it needs 300 GB of memory"} if "lekiwi" in ask.kind
        else holds(ask, beside, most))
    plays = Plays(monkeypatch)
    said: list[str] = []
    ran = rtb.run(bench({"case": W01, "seeds": [0]}, robots=("turtlebot3", "lekiwi")), solver="house",
                  out=tmp_path / "run", say=said.append)
    assert ran.code == 2 and ran.passed is None and [c[1] for c in plays.calls] == ["turtlebot3"], said
    skipped = {r["id"]: r for r in ran.trials}["1-w01-lekiwi-seed0"]
    assert skipped["outcome"] == "not judged"
    assert skipped["why"] == "skipped: this machine can't play it: it needs 300 GB of memory"


def test_a_camera_trial_every_gpu_here_is_too_small_to_draw_is_one_the_machine_could_never_hold(monkeypatch, tmp_path):
    """A machine whose one GPU has less memory in all than a renderer needs free (rtb/render/health.py's `too_small`)
    could never hold the camera trials, and asks its keeper nothing of them: the run skips them with why."""
    from rtb.hosts import gpus
    from rtb.render import health

    small = gpus.Gpu(0, "nvidia", "a 4 GB card", "nvidia", ("/dev/dri/card1", "/dev/dri/renderD128"), 3.8, smi=0)
    monkeypatch.setattr(gpus, "_FOUND", [small])
    monkeypatch.delenv(gpus.SETTING, raising=False)  # auto: a camera draws on the GPU
    monkeypatch.setattr(health, "gpu_state", lambda smi=0: {"temp_c": 40.0, "free_mb": 3700.0, "used_mb": 196.0,
                                                            "util": 0.0})
    holds, asked = keeper.holds, []
    monkeypatch.setattr(keeper, "holds", lambda ask, beside=(), most=256: asked.append(ask.devices)
                        or holds(ask, beside, most))
    plays = Plays(monkeypatch)
    said: list[str] = []
    ran = rtb.run(bench({"case": W01, "seeds": [0]}), solver="house", out=tmp_path / "run", say=said.append)
    assert ran.code == 2 and plays.calls == [] and asked == [], (said, asked)
    skipped = ran.trials[0]
    why = ("skipped: this machine can't play it: gpu:0: the GPU has 3896 MB in all, under the 4000 MB a renderer needs "
           "free there (RTB_GPU_MIN_FREE_MB)")
    assert skipped["outcome"] == "not judged" and skipped["why"].startswith(why), skipped


def test_a_first_ctrl_c_drains_the_run_and_a_second_stops_what_is_under_way(monkeypatch, tmp_path):
    """Three trials, one at a time. The first ends after a Ctrl-C: nothing more starts, the third is skipped, the
    first's record is kept. With a second Ctrl-C the trial under way is stopped, its record saying so. Each run exits
    130."""
    monkeypatch.setenv(keeper.MOST, "1")
    for presses in (1, 2):
        def how(n, case, robot, seed, player, presses=presses):
            if n == 0:
                for _ in range(presses):
                    os.kill(os.getpid(), signal.SIGINT)
                    time.sleep(0.3)  # the handler runs in the main thread, which waits on the run
                if presses == 2:
                    while True:
                        stopping.sleep(0.05)
            return record(case, robot, seed, player)

        Plays(monkeypatch, how)
        said: list[str] = []
        ran = rtb.run(bench({"case": W01, "seeds": [0, 1, 2]}), solver="house", out=tmp_path / f"run{presses}",
                      say=said.append)
        rows = {r["id"]: r for r in ran.trials}
        assert ran.code == 130, said
        first = rows["1-w01-turtlebot3-seed0"]
        if presses == 1:
            assert first["outcome"] == "passed"
        else:
            assert first["outcome"] == "not judged" and "it was stopped" in first["why"], first
        assert [r["outcome"] for r in ran.trials[1:]] == ["not judged"] * 2
        assert all(r["why"].startswith("skipped: ") and "Ctrl-C" in r["why"] for r in ran.trials[1:]), ran.trials


def test_a_runs_budget_drains_it_and_a_solvers_secret_is_kept_by_its_name_alone(monkeypatch, tmp_path):
    """A solver in a box (its image stood in for) reports $0.03 a try, one at a time, and its first try is void: what
    a void try spent counts as any try's, so once $0.05 is spent, after two tries, the run drains, and the rest are
    skipped with why. The solver's secret is named in run.json, and its value is in no file of the run."""
    monkeypatch.setenv(keeper.MOST, "1")
    monkeypatch.setenv("RTB_TEST_KEY", "hush-it-is-secret")
    plays = Plays(monkeypatch, lambda n, case, robot, seed, player: record(
        case, robot, seed, player, usd=0.03, void="world_lag" if n == 0 else None))
    solver = {"image": "my-solver", "command": "go", "secrets": ["RTB_TEST_KEY"]}
    out = tmp_path / "run"
    ran = rtb.run(bench({"case": W01, "seeds": [0, 1, 2, 3]}, solver=solver, budget_usd=0.05), out=out,
                  say=lambda _: None)
    outcomes = [r["outcome"] for r in ran.trials]
    assert len(plays.calls) == 2 and outcomes.count("passed") == 1 and outcomes.count("not judged") == 3, outcomes
    assert "skipped: its budget of $0.05 is spent ($0.06 reported)" in [r["why"] for r in ran.trials]
    assert ran.code == 2 and ran.report()["spent_usd"] == 0.06  # the void try's $0.03 is in its trial's row
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["secrets"] == ["RTB_TEST_KEY"]
    assert not [p for p in out.rglob("*") if p.is_file() and b"hush-it-is-secret" in p.read_bytes()]


def test_a_try_that_voids_once_the_run_has_drained_is_not_played_again_and_the_run_ends(monkeypatch, tmp_path):
    """Two of a solver's trials at once: what the first spent drains the run, and the second's try, under way, then
    voids (the machine's fault). Nothing more starts, so it is not played again: its void try is its record, saying
    why, and the run ends."""
    monkeypatch.setenv(keeper.MOST, "2")
    drained = threading.Event()
    said: list[str] = []

    def how(n, case, robot, seed, player):
        if seed == 0:
            return record(case, robot, seed, player, usd=0.1)
        assert drained.wait(10), said
        return record(case, robot, seed, player, usd=0.01, void="world_lag")

    def say(text: str) -> None:
        said.append(text)
        if text.startswith("the run drains"):
            drained.set()

    plays = Plays(monkeypatch, how)
    result: dict = {}
    runner = threading.Thread(target=lambda: result.update(ran=rtb.run(
        bench({"case": W01, "seeds": [0, 1]}, solver={"image": "my-solver", "command": "go"}, budget_usd=0.05),
        out=tmp_path / "run", say=say)), daemon=True)
    runner.start()
    runner.join(30)
    assert "ran" in result, said  # it ended
    ran = result["ran"]
    assert len(plays.calls) == 2 and [r["outcome"] for r in ran.trials] == ["passed", "not judged"], said
    assert ran.code == 2 and ran.report()["spent_usd"] == 0.11, said
    assert "; void, and not run again: its budget of $0.05 is spent" in ran.trials[1]["why"], ran.trials[1]


def test_check_play_has_the_house_play_every_trial_and_names_any_it_did_not_do(monkeypatch, tmp_path, capsys):
    """`rtb check FILE --play`: the house plays each trial as `rtb run` plays it, and a lone trial it did not do is
    named, a task its robot may not be able to do: exit 1. So is one it did whose goal held as it was given, which is
    no task (it judges no robot). A Ctrl-C drains it as it drains a run: exit 130."""
    monkeypatch.setenv(keeper.MOST, "1")
    path = tmp_path / "errands.yaml"
    path.write_text(json.dumps(bench({"case": W01, "seeds": [0, 1]})), encoding="utf-8")
    Plays(monkeypatch, lambda n, case, robot, seed, player: record(case, robot, seed, player,
                                                                         success=seed != 1))
    assert main(["check", str(path), "--play", "--out", str(tmp_path / "run")]) == 1
    printed = capsys.readouterr().out
    assert "the house did not do: 1-w01-turtlebot3-seed1 (failed: it did not succeed" in printed, printed

    def done_as_given(n, case, robot, seed, player):
        done = record(case, robot, seed, player)
        done["result"]["held_when_given"] = seed == 1
        return done

    Plays(monkeypatch, done_as_given)
    assert main(["check", str(path), "--play", "--out", str(tmp_path / "given")]) == 1
    printed = capsys.readouterr().out
    assert "the house did every trial" in printed, printed
    assert "no task, its goal held as it was given: 1-w01-turtlebot3-seed1 (seed 1, task 1)" in printed, printed

    def how(n, case, robot, seed, player):
        if n == 0:
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.3)  # the handler runs in the main thread, which waits on the run
        return record(case, robot, seed, player)

    Plays(monkeypatch, how)
    assert main(["check", str(path), "--play", "--out", str(tmp_path / "run2")]) == 130


def test_the_longest_trials_start_first(monkeypatch, tmp_path):
    """A run ends with its last trial. One of twenty minutes that began last ended a run ten minutes late."""
    plays, path = Plays(monkeypatch), tmp_path / "b.yaml"
    monkeypatch.setenv(keeper.MOST, "1")
    cases = ["task-28-city-evasive-pursuit", "task-17-depot-dusty-bay-sweep", "task-10-hospital-pharmacy-loop"]  # 190, 1180, 820 s
    entries = [{"case": f"suites/standard/cases/{case}.yaml", "seeds": [0]} for case in cases]
    path.write_text(json.dumps(bench(*entries, robots=[], solver="house:idle")), encoding="utf-8")
    rtb.run(path, out=tmp_path / "run", say=lambda _: None)
    assert [case for case, *_ in plays.calls] == [cases[1], cases[2], cases[0]]
