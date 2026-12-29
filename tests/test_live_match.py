"""A match and a team played to their record (rtb/trial/play.py's `play`), with no Docker: the trial is a stand-in whose
world's record is the fake plant's, and each solver's command a stand-in for its run in its box. What a match's trial
keeps apart is tests/test_versus_seal.py's, in Docker."""

import copy
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from casefiles import case as cached_case

from rtb.bench.report import measured_usd, outcome
from rtb.box import login
from rtb.box import solver as box
from rtb.box.solver import Ran, Solver
from rtb.core import stopping
from rtb.core.agents import AGENTS
from rtb.core.runner import run_match
from rtb.core.usage import Usage
from rtb.fake.plant import KinematicPlant
from rtb.hosts.room import NoAnswer
from rtb.record.inputs import case_of
from rtb.trial import play as P
from rtb.trial import trial as T

ROOT = Path(__file__).resolve().parents[1]
V01, RACE = ROOT / "tests" / "fixtures" / "v01.yaml", ROOT / "cases" / "versus" / "sv-race.yaml"
MINE = Solver(name="mine", image="mine:1", command=["go"])
THEIRS = Solver(name="theirs", image="theirs:2", command=["run", "--fast"])


@pytest.fixture
def stand_ins(monkeypatch):
    """The state that says how the stand-ins behave, and what they were asked. The world's record is the fake plant's
    match, which b, the reference, wins."""
    told = cached_case(RACE).limit_s
    world = run_match(KinematicPlant(), cached_case(V01).model_copy(update={"limit_s": told}), 0,
                      AGENTS["do-nothing"](), AGENTS["reference"]())
    state = {"made": [], "boxes": [], "ran": [],  # each trial's arguments, the boxes made, and the solvers run
             "both": None,  # a barrier that every solver waits at, so that they run at once
             "crash": set(),  # the sides whose command can't be run
             "no_box": None,  # what making a box fails with, a login's lend among it
             "left": {},  # by side, what its box's `/work` keeps
             "stop": None, "unjudged": [], "no_result": [],  # what judging raises, fails with, or finds void
             "scored": [], "says": {}}  # the faults held against a container, and what more the world's result says

    class Trial:
        cameras = ()
        ended = None  # its world wrote its result

        def __init__(self, case_path, seed, out_dir, **kw):
            state["made"].append(kw)
            self.out_dir = Path(out_dir)
            self.sides = {side: SimpleNamespace(link=None, fragments=0, lent=login.Lent(f"box-{side}"), given_back=[])
                          for side in kw["players"]}
            self.loans = [side.lent for side in self.sides.values()]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            for side, text in state["left"].items():
                work = self.out_dir / side / "solver" / "work"
                work.mkdir(parents=True, exist_ok=True)
                (work / "notes.txt").write_text(text, encoding="utf-8")

        def box(self, side):
            state["boxes"].append(side)
            if state["no_box"] is not None:
                raise state["no_box"]
            return f"box-{side}"

        def start_clock(self):
            pass

        def over(self):
            return True

        def result(self, wait_s):
            if state["stop"] is not None:
                raise state["stop"]
            if state["no_result"]:
                return {"void": state["no_result"].pop()}
            if state["unjudged"]:
                raise T.Unjudged(state["unjudged"].pop(), copy.deepcopy(world), None, [])
            return {**copy.deepcopy(world), **copy.deepcopy(state["says"]), "scored": list(state["scored"])}

    def run(solver, task, container, timeout_s, ended=None, lent=None, live=None):
        side = container.removeprefix("box-")
        assert lent.box == container
        if state["both"] is not None:
            state["both"].wait()
        if side in state["crash"]:
            raise RuntimeError("no such program in its box")
        state["ran"].append((side, solver.name, task))
        return Ran(f"{side} was here\n", "", 0, box.ALLOWANCE if timeout_s <= 0 else None, times=[0.1],
                   started_at=1.0)

    monkeypatch.setattr(T, "build", lambda *a, **k: None)
    monkeypatch.setattr(T, "Trial", Trial)
    monkeypatch.setattr(box, "version", lambda solver: f"{solver.image}@stub")
    monkeypatch.setattr(box, "command_of", lambda solver: list(solver.command))
    monkeypatch.setattr(box, "run", run)
    return state


def test_two_solvers_play_a_match_each_in_its_own_box_with_its_own_task_and_transcript(stand_ins, tmp_path):
    """Both at once. The match is valid when both sides are."""
    stand_ins["both"] = threading.Barrier(2, timeout=10)
    record = P.play(RACE, 0, {"a": MINE, "b": THEIRS}, tmp_path)
    (made,) = stand_ins["made"]
    assert made["players"] == {"a": T.SOLVER, "b": T.SOLVER} and made["images"] == {"a": "mine:1", "b": "theirs:2"}
    assert sorted(stand_ins["boxes"]) == ["a", "b"]
    assert sorted((side, name) for side, name, _ in stand_ins["ran"]) == [("a", "mine"), ("b", "theirs")]
    for side, _, task in stand_ins["ran"]:
        assert (tmp_path / side / "solver" / "prompt.txt").read_text(encoding="utf-8") == task and "Task:" in task
        assert "Do not look up RoboTaskBench" in task  # each first task ends with the soft block
        assert (tmp_path / side / "solver" / "transcript.jsonl").read_text(encoding="utf-8") == f"{side} was here\n"
    assert record["valid"] and record["match"] and record["players"] == {"a": "mine", "b": "theirs"}
    assert record["result"]["outcome"] == "b" and record["solver_version"] == {"a": "mine:1@stub", "b": "theirs:2@stub"}
    assert {side: record["sides"][side]["agent_exit"] for side in "ab"} == {"a": 0, "b": 0}
    assert record["share"] == MINE.box_share.block() and record["way_out"] == {"internet": True, "reach": []}


def test_both_players_and_the_world_get_the_same_overridden_match_clock(stand_ins, tmp_path):
    record = P.play(RACE, 0, {"a": MINE, "b": THEIRS}, tmp_path, limit_s=37.5)
    assert stand_ins["made"][0]["limit_s"] == record["limit_s"] == 37.5
    assert [s["limit_s"] for s in record["sides"].values()] == [37.5, 37.5]
    assert len(stand_ins["ran"]) == 2 and all("37.5 s" in text for _, _, text in stand_ins["ran"])
    assert not record["valid"]  # this stand-in's world ran the case's own clock


def test_the_house_plays_a_side_with_no_box_and_its_side_is_none_of_a_solvers(stand_ins, tmp_path):
    record = P.play(RACE, 0, {"a": MINE, "b": "reference"}, tmp_path / "one")
    assert stand_ins["made"][0]["players"] == {"a": T.SOLVER, "b": "reference"}
    assert stand_ins["boxes"] == ["a"] and [side for side, _, _ in stand_ins["ran"]] == ["a"]
    assert record["players"] == {"a": "mine", "b": "house:reference"} and record["valid"]
    house = record["sides"]["b"]
    assert house["valid"] and house["problems"] == [] and house["network"] is None and "agent_exit" not in house, house
    assert not (tmp_path / "one" / "b").exists()

    alone = P.play(RACE, 0, {"a": "reference", "b": "idle"}, tmp_path / "none")
    assert stand_ins["made"][1]["players"] == {"a": "reference", "b": "idle"} and "share" not in stand_ins["made"][1]
    assert stand_ins["boxes"] == ["a"] and alone["valid"] and alone["config"] == {"name": "house"}
    assert alone["players"] == {"a": "house:reference", "b": "house:idle"}


@pytest.mark.parametrize("scripted", [False, True])
def test_roster_launches_one_solver_per_active_robot_and_none_for_scripts(stand_ins, tmp_path, scripted):
    path = tmp_path / "team.yaml"
    guide = {"id": "guide", "robot": "microduck", "spawn": "living"}
    if scripted:
        guide.update(role="scripted", script={"goal": "kitchen"})
    path.write_text(json.dumps({
        "id": "team", "engine": "mujoco", "world": "house", "say": "Take the lead in the study.",
        "category": ["go"], "limit_s": 60, "seeds": {"dev": [0]},
        "roster": [guide, {"id": "cargo", "robot": "lekiwi", "spawn": "hall"}],
        "success": {"inside": {"entity": "cargo", "region": "study"}},
    }))
    names = {"cargo"} if scripted else {"guide", "cargo"}
    stand_ins["both"] = threading.Barrier(len(names), timeout=5)
    stand_ins["says"] = {"sides": {name: {"cost": {"source": "reported", "usd": 0.25}} for name in names},
                         "outcome": "team", "success": True}
    out = tmp_path / "run"
    record = P.play(path, 0, MINE, out)
    assert set(stand_ins["boxes"]) == names == set(record["sides"])
    assert {side for side, _, _ in stand_ins["ran"]} == names
    for side, _, task in stand_ins["ran"]:
        assert f"robot named {side}" in task and "This is a race" not in task
        assert ("LeKiwi" in task, "Microduck" in task) == (side == "cargo", side == "guide")
        assert (out / side / "solver" / "transcript.jsonl").read_text() == f"{side} was here\n"
    saved = json.loads((out / "trial.json").read_text())
    assert names == set(saved["players"]) == set(saved["solvers"]) == set(case_of(out).solver_entities)
    assert {entity: info["name"] for entity, info in saved["robots"].items()} == {"cargo": "lekiwi", "guide": "microduck"}
    assert record["valid"] and outcome(record)[0] == "passed" and measured_usd(record) == 0.25 * len(names)
    if scripted:
        assert not (out / "guide" / "solver").exists()
        with pytest.raises(ValueError, match="a player for each side"):
            P.play(path, 0, {"cargo": MINE, "guide": THEIRS}, tmp_path / "wrong")


def test_a_matchs_boxes_are_twins_and_its_players_are_solvers_or_the_house(stand_ins, tmp_path):
    """Anything else is refused by name before anything is made."""
    for other, why in ((Solver(name="big", share={"cpus": 2}), "its boxes are twins"),
                       (Solver(name="shut", internet=False), "its boxes are twins"),
                       ("champion", "a player is a solver or the house")):
        with pytest.raises(ValueError, match=why):
            P.play(RACE, 0, {"a": MINE, "b": other}, tmp_path)
    with pytest.raises(ValueError, match="a player for each side"):
        P.play(RACE, 0, {"a": MINE}, tmp_path)
    assert not stand_ins["made"]
    assert P.play(RACE, 0, MINE, tmp_path)["players"] == {"a": "mine", "b": "mine"}  # one solver plays both


def test_a_command_that_cannot_be_run_is_its_sides_problem_and_the_other_plays_on(stand_ins, tmp_path):
    stand_ins["crash"] = {"a"}
    record = P.play(RACE, 0, {"a": MINE, "b": THEIRS}, tmp_path)
    assert [side for side, _, _ in stand_ins["ran"]] == ["b"]
    assert not record["valid"] and record["sides"]["b"]["valid"] and not record["sides"]["a"]["valid"]
    assert any("could not be run" in problem for problem in record["sides"]["a"]["problems"])


def test_a_docker_that_does_not_answer_as_a_box_is_made_voids_the_trial_at_no_cost_and_starts_no_solver(stand_ins,
                                                                                                          tmp_path):
    stand_ins["no_box"] = NoAnswer("docker cp did not answer in 30 s")
    record = P.play(RACE, 0, {"a": MINE, "b": THEIRS}, tmp_path)
    assert record["problems"] == ["the solver never started: NoAnswer: docker cp did not answer in 30 s"]
    assert record["result"]["void"]["failure"] == "no_answer" and not record["valid"] and stand_ins["ran"] == []
    assert [side["cost"] for side in record["sides"].values()] == [Usage.not_started().block()] * 2


def test_a_world_that_left_no_result_and_a_judging_that_failed_void_the_match(stand_ins, tmp_path):
    stand_ins["no_result"] = [{"failure": "memory_killed", "why": "the kernel killed the world"}]
    gone = P.play(RACE, 0, {"a": MINE, "b": "reference"}, tmp_path / "gone")
    assert not gone["valid"] and gone["result"] == {"void": {"failure": "memory_killed",
                                                             "why": "the kernel killed the world"}}
    stand_ins["unjudged"] = [OSError("no word from Docker")]
    unjudged = P.play(RACE, 0, {"a": MINE, "b": "reference"}, tmp_path / "unjudged")
    assert not unjudged["valid"] and unjudged["result"]["void"]["failure"] == "unjudged"
    assert any("judging of the run failed" in note for note in unjudged["notes"])


def test_a_match_stopped_before_its_record_keeps_its_folder_scrubbed_all_the_same(stand_ins, tmp_path, monkeypatch):
    """A run's machine sends the folder on, record or none: a solver's secret in its `/work` must not go with it."""
    monkeypatch.setenv("RTB_TEST_KEY", "k" * 24)
    keyed = Solver.of({"name": "keyed", "image": "mine:1", "command": ["go"], "secrets": ["RTB_TEST_KEY"]})
    stand_ins["left"] = {"a": "my key is " + "k" * 24}
    stand_ins["stop"] = stopping.Stopped()
    with pytest.raises(stopping.Stopped):
        P.play(RACE, 0, {"a": keyed, "b": "reference"}, tmp_path)
    assert (tmp_path / "a" / "solver" / "work" / "notes.txt").read_text(encoding="utf-8") == "my key is [secret]"
    assert not (tmp_path / "result.json").exists()


def test_a_box_stopped_past_its_disks_cap_is_scored_on_its_own_side_alone(stand_ins, tmp_path):
    why = "the box wrote 10.50 GiB of its own, past the 10 GiB it may: stopped"
    stand_ins["scored"].append({"failure": "disk_cap", "container": "box", "name": "box-b", "why": why,
                                "bytes": 10.5 * 2**30, "cap": 10 * 2**30})
    record = P.play(RACE, 0, {"a": MINE, "b": THEIRS}, tmp_path)
    assert f"disk_cap: {why}" in record["sides"]["b"]["notes"], record["sides"]["b"]
    assert [s["name"] for s in record["result"]["sides"]["b"]["scored"]] == ["box-b"]
    assert not any("disk_cap" in n for n in record["sides"]["a"]["notes"] + record["notes"]), record
    assert "scored" not in record["result"]["sides"]["a"]


def test_a_match_some_of_whose_files_could_not_be_written_has_a_note_of_each_and_counts_all_the_same(stand_ins,
                                                                                                      tmp_path):
    stand_ins["says"] = {"unsaved": {"trace.jsonl": "OSError('no space left')"}}
    record = P.play(RACE, 0, {"a": MINE, "b": "reference"}, tmp_path)
    assert record["valid"] and "not saved, trace.jsonl: OSError('no space left')" in record["notes"], record["notes"]
