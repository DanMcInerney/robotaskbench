"""A match played to its record (rtb/trial/play.py's `play_match`), with no Docker: the trial is a stand-in whose
world's record is the fake plant's (`runner.run_match` on tests/fixtures/v01.yaml), and each solver's command a
stand-in for its run in its box. The case is the drone race, sv-race-air.

What a match's trial itself keeps apart is tests/test_versus_seal.py's, in Docker."""

import copy
import json
import threading
from pathlib import Path

import pytest
from casefiles import case as cached_case

from rtb.box import login
from rtb.box import solver as box
from rtb.box.solver import Ran, Solver
from rtb.core import stopping
from rtb.core.agents import AGENTS
from rtb.core.runner import run_match
from rtb.fake.plant import KinematicPlant
from rtb.trial import play as P
from rtb.trial import trial as T

ROOT = Path(__file__).resolve().parents[1]
V01, RACE = ROOT / "tests" / "fixtures" / "v01.yaml", ROOT / "cases" / "versus" / "sv-race-air.yaml"
pytestmark = pytest.mark.contract
MINE, THEIRS = Solver(name="mine", image="mine:1", command=["go"]), Solver(name="theirs", image="theirs:2",
                                                                          command=["run", "--fast"])


@pytest.fixture
def stand_ins(monkeypatch):
    """The trial a stand-in, its world's record the fake plant's match (b, the reference, wins); each solver's run a
    stand-in that waits for the other's launch where there are two (so both run at once) and prints its side's name.
    `crash` names a side whose command cannot be run; `made` is what each trial was made with; `unjudged` what the
    trial's judging fails with and `no_result` the voids of worlds that left none, each once; `scored` the faults the
    trial found against a container and `says` what more the world's result says; `stop`, what the trial's judging
    raises instead (an operator's stop), and `left`, by side, the text its box's `/work` keeps as the trial ends."""
    told = cached_case(RACE).limit_s
    world = run_match(KinematicPlant(), cached_case(V01).model_copy(update={"limit_s": told}), 0,
                      AGENTS["do-nothing"](), AGENTS["reference"]())
    state = {"crash": set(), "made": [], "boxes": [], "ran": [], "unjudged": [], "no_result": [], "both": None,
             "scored": [], "says": {}, "stop": None, "left": {}}

    class Trial:
        link = None
        ended = None  # its world wrote its result

        def __init__(self, case_path, seed, out_dir, **kw):
            state["made"].append(kw)
            self.out_dir = Path(out_dir)
            self.fragments = dict.fromkeys(kw["players"], 0)
            self.links = dict.fromkeys(kw["players"])
            self.lent = {side: login.Lent(f"box-{side}") for side in kw["images"]}
            self.given_back = {}  # nothing lent, nothing given back as it ends

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            for side, text in state["left"].items():  # its `/work`, kept as the real one's teardown keeps it
                work = self.out_dir / side / "solver" / "work"
                work.mkdir(parents=True, exist_ok=True)
                (work / "notes.txt").write_text(text, encoding="utf-8")

        def folder(self, side):
            return self.out_dir / side

        def box(self, side):
            state["boxes"].append(side)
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

    def run(solver, task, container, timeout_s, ended=None, lent=None):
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
    """Each side's solver is launched in its own box with its own first task, both at once; each has its own
    transcript and its own part of the record, and the match is valid when both are."""
    stand_ins["both"] = threading.Barrier(2, timeout=10)
    record = P.play_match(RACE, 0, {"a": MINE, "b": THEIRS}, tmp_path)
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
    record = P.play_match(RACE, 0, {"a": MINE, "b": THEIRS}, tmp_path, limit_s=37.5)
    assert stand_ins["made"][0]["limit_s"] == record["limit_s"] == 37.5
    assert [s["limit_s"] for s in record["sides"].values()] == [37.5, 37.5]
    assert len(stand_ins["ran"]) == 2 and all("37.5 s" in text for _, _, text in stand_ins["ran"])
    # This stand-in world actually ran the original clock.
    assert not record["valid"]


def test_the_house_plays_a_side_with_no_box_and_its_side_is_none_of_a_solvers(stand_ins, tmp_path):
    """A side the house plays has no box, no task and no transcript: the trial is told its level, and the record
    names it. A match the house plays alone starts no solver at all."""
    record = P.play_match(RACE, 0, {"a": MINE, "b": "reference"}, tmp_path / "one")
    assert stand_ins["made"][0]["players"] == {"a": T.SOLVER, "b": "reference"}
    assert stand_ins["boxes"] == ["a"] and [side for side, _, _ in stand_ins["ran"]] == ["a"]
    assert record["players"] == {"a": "mine", "b": "house:reference"} and record["valid"]
    assert record["sides"]["b"] == {"player": "house:reference", "network": None, "limit_s": record["limit_s"],
                                    "problems": [], "notes": [], "valid": True}
    assert not (tmp_path / "one" / "b").exists()

    alone = P.play_match(RACE, 0, {"a": "reference", "b": "idle"}, tmp_path / "none")
    assert stand_ins["made"][1]["players"] == {"a": "reference", "b": "idle"} and "share" not in stand_ins["made"][1]
    assert stand_ins["boxes"] == ["a"] and alone["valid"] and alone["config"] == {"name": "house"}
    assert alone["players"] == {"a": "house:reference", "b": "house:idle"}


@pytest.mark.parametrize("scripted", [False, True])
def test_roster_launches_one_solver_per_active_robot_and_none_for_scripts(stand_ins, tmp_path, scripted):
    from rtb.bench.report import measured_usd, outcome
    from rtb.record import case_of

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
    record = P.play_match(path, 0, MINE, out)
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
            P.play_match(path, 0, {"cargo": MINE, "guide": THEIRS}, tmp_path / "wrong")


def test_a_matchs_boxes_are_twins_and_its_players_are_solvers_or_the_house(stand_ins, tmp_path):
    """Refused by name before anything is made: two solvers whose boxes differ in their share or their way out, a
    player that is neither a solver nor a level of the house's, and a side with no player."""
    for other, why in ((Solver(name="big", share={"cpus": 2}), "its boxes are twins"),
                       (Solver(name="shut", internet=False), "its boxes are twins"),
                       ("champion", "the house has no level")):
        with pytest.raises(ValueError, match=why):
            P.play_match(RACE, 0, {"a": MINE, "b": other}, tmp_path)
    with pytest.raises(ValueError, match="a player for each side"):
        P.play_match(RACE, 0, {"a": MINE}, tmp_path)
    assert not stand_ins["made"]
    assert P.play_match(RACE, 0, MINE, tmp_path)["players"] == {"a": "mine", "b": "mine"}  # one solver plays both


def test_a_command_that_cannot_be_run_is_its_sides_problem_and_the_other_plays_on(stand_ins, tmp_path):
    stand_ins["crash"] = {"a"}
    record = P.play_match(RACE, 0, {"a": MINE, "b": THEIRS}, tmp_path)
    assert [side for side, _, _ in stand_ins["ran"]] == ["b"]
    assert not record["valid"] and record["sides"]["b"]["valid"] and not record["sides"]["a"]["valid"]
    assert any("could not be run" in problem for problem in record["sides"]["a"]["problems"])


def test_a_world_that_left_no_result_and_a_judging_that_failed_void_the_match(stand_ins, tmp_path):
    stand_ins["no_result"] = [{"failure": "memory_killed", "why": "the kernel killed the world"}]
    gone = P.play_match(RACE, 0, {"a": MINE, "b": "reference"}, tmp_path / "gone")
    assert not gone["valid"] and gone["result"] == {"void": {"failure": "memory_killed",
                                                             "why": "the kernel killed the world"}}
    stand_ins["unjudged"] = [OSError("no word from Docker")]
    unjudged = P.play_match(RACE, 0, {"a": MINE, "b": "reference"}, tmp_path / "unjudged")
    assert not unjudged["valid"] and unjudged["result"]["void"]["failure"] == "unjudged"
    assert any("judging of the run failed" in note for note in unjudged["notes"])


def test_a_match_stopped_before_its_record_keeps_its_folder_scrubbed_all_the_same(stand_ins, tmp_path, monkeypatch):
    """A trial that ends any other way than with its record, an operator's stop among them, keeps its folder all the
    same, and a run's machine sends it on: what its solver left in its `/work` is scrubbed of the solver's secrets
    there as a recorded trial's is (play.py's `_scrubbed_anyway`), and the stop is what its caller hears."""
    monkeypatch.setenv("RTB_TEST_KEY", "k" * 24)
    keyed = Solver.of({"name": "keyed", "image": "mine:1", "command": ["go"], "secrets": ["RTB_TEST_KEY"]})
    stand_ins["left"] = {"a": "my key is " + "k" * 24}
    stand_ins["stop"] = stopping.Stopped()
    with pytest.raises(stopping.Stopped):
        P.play_match(RACE, 0, {"a": keyed, "b": "reference"}, tmp_path)
    assert (tmp_path / "a" / "solver" / "work" / "notes.txt").read_text(encoding="utf-8") == "my key is [secret]"
    assert not (tmp_path / "result.json").exists()  # no record: the folder alone


def test_a_box_stopped_past_its_disks_cap_is_scored_on_its_own_side_alone(stand_ins, tmp_path):
    """The trial scores a container past its disk's cap at the top of its result, naming it (`Trial._past_cap`): in a
    match the fault is the side's whose box it names, in that side's result and notes as a lone trial's are
    (classify.py), and on neither the other side nor the match's own notes."""
    why = "the box wrote 10.50 GiB of its own, past the 10 GiB it may: stopped"
    stand_ins["scored"].append({"failure": "disk_cap", "container": "box", "name": "box-b", "why": why,
                                "bytes": 10.5 * 2**30, "cap": 10 * 2**30})
    record = P.play_match(RACE, 0, {"a": MINE, "b": THEIRS}, tmp_path)
    assert f"disk_cap: {why}" in record["sides"]["b"]["notes"], record["sides"]["b"]
    assert [s["name"] for s in record["result"]["sides"]["b"]["scored"]] == ["box-b"]
    assert not any("disk_cap" in n for n in record["sides"]["a"]["notes"] + record["notes"]), record
    assert "scored" not in record["result"]["sides"]["a"]


def test_a_match_some_of_whose_files_could_not_be_written_has_a_note_of_each_and_counts_all_the_same(stand_ins,
                                                                                                      tmp_path):
    """The world names them in the match's own result, which no side's has, so classifying the sides alone would
    never see them."""
    stand_ins["says"] = {"unsaved": {"trace.jsonl": "OSError('no space left')"}}
    record = P.play_match(RACE, 0, {"a": MINE, "b": "reference"}, tmp_path)
    assert record["valid"] and "not saved, trace.jsonl: OSError('no space left')" in record["notes"], record["notes"]
