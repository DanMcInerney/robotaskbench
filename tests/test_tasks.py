"""A case with several tasks (`Case.tasks`): one episode, the tasks given one at a time, on the fake plant."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from score_checks import check_pass_score

from rtb.box import task as told
from rtb.box.task import first_task
from rtb.core.agents import DoNothing, LateReference, Reference, ReplayAgent
from rtb.core.case import SETTLE_S, Case, load_case
from rtb.core.episode import Episode, drive
from rtb.core.pairs import case_for
from rtb.core.runner import run_episode, run_gates
from rtb.fake.plant import KinematicPlant
from rtb.record.autopsy import autopsy, render_autopsy
from rtb.testing.baselines import summarize
from rtb.trial.live import Solver
from tests.ros_node import Recorder, recorded

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def case():
    return load_case(FIX / "f02.yaml")


def _file(tmp_path, **changes) -> Path:
    """f02's file, on its flat, with `changes` to its keys."""
    data = yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8")) | {"world": str(FIX / "flat.yaml")} | changes
    path = tmp_path / "f02.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


THERE, BACK = yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8"))["tasks"]


def _inside(region: str) -> dict:
    return {"inside": {"entity": "robot", "region": region}}


def test_a_case_with_tasks_reads_as_the_whole_of_them_and_each_task_as_a_case_of_its_own(case):
    assert case.category == ["go", "go"] and case.say == "Go to the kitchen."
    assert case.success == {"then": [t.success for t in case.tasks]}
    assert case.limit_s == 70 and case.reference == {}
    first, second = case.legs()
    assert (first.say, first.category, first.limit_s, first.part) == ("Go to the kitchen.", ["go"], 40, 0)
    assert (second.say, second.reference, second.part) == ("Go back to the hall.", {"kind": "route", "goal": "hall"}, 1)
    assert first.tasks is None and first.movers == case.movers and first.robot == case.robot
    # each task's own, and the window in which the first one's claim is judged
    assert case.limit() == 40 + 30 + first.claim_window_s
    assert Case.model_validate(case.model_dump()) == case  # as it is saved beside a run, and read again
    one = load_case(FIX / "f01.yaml")
    assert one.legs() == [one] and one.tasks is None


def test_a_limit_set_on_a_case_with_tasks_is_each_tasks_own(case):
    short = case.model_copy(update={"limit_s": 10.0})
    assert [t.limit_s for t in short.tasks] == [10, 10] and short.limit_s == 20
    timed = case.timed(scale=2.0)
    assert [t.limit_s for t in timed.tasks] == [80, 60] and timed.limit_from_reference is None


@pytest.mark.parametrize("changes, why", [
    ({"say": "Go to the kitchen, then the hall."}, "gives no `say` of its own"),
    ({"limit_s": 100}, "gives no `limit_s` of its own"),
    ({"part": 0}, "gives no `part`"),
    ({"tasks": [THERE, {**BACK, "success": {"then": [THERE["success"], BACK["success"]]}}]},
     "task 2 has parts of its own"),
    ({"tasks": [{**THERE, "success": {"answered": {}}}, BACK]}, "task 1 asks a question"),
    ({"tasks": [THERE]}, "at least 2"),
])
def test_a_case_with_tasks_says_each_thing_in_one_place_and_each_task_is_one_order(tmp_path, changes, why):
    with pytest.raises(ValueError, match=why):
        load_case(_file(tmp_path, **changes))


def test_the_reference_does_each_task_in_turn_from_where_the_last_left_it(case):
    r = run_episode(KinematicPlant(), case, 0, Reference())
    first, second = r["tasks"]
    assert r["success"] and r["score"] == {"value": 0.9766, "progress": 1.0, "parts_done": 2, "of": 2,
                                           "stopped_at": None}
    assert [t["score"]["value"] for t in r["tasks"]] == [0.9784, 0.9748]
    check_pass_score(r)
    assert first["success"] and second["success"] and r["success_basis"] == "first_hold"
    assert first["given_t"] == 0 and second["given_t"] == first["time_to_success_s"]
    assert second["time_s"] == pytest.approx(second["time_to_success_s"] - second["given_t"])
    assert r["time_to_success_s"] == second["time_to_success_s"] == r["sim_time_s"]
    assert [t["category"] for t in r["tasks"]] == ["go", "go"] and [t["task"] for t in r["tasks"]] == [1, 2]
    # a case with one task reports none
    assert "tasks" not in run_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, Reference())


def test_doing_nothing_earns_nothing_even_when_the_second_goal_already_holds(case):
    r = run_episode(KinematicPlant(), case, 0, DoNothing())
    assert not r["success"] and r["sim_time_s"] == 41.05 and [t["given_t"] for t in r["tasks"]] == [0, 40]
    assert r["score"]["value"] == 0 and r["score"]["stopped_at"] == {"part": 0, "category": "go"}
    assert run_gates(KinematicPlant, case, save=False)["gates_pass"]


def test_timeout_and_exact_deadline_are_decided_before_advancing(case):
    # Repeat the same distant goal so the second assignment after a miss requires real travel.
    first = case.tasks[0]
    short = first.model_copy(update={"limit_s": .1})
    missed = case.model_copy(update={"tasks": [short, first]})
    r = run_episode(KinematicPlant(), missed, 0, Reference())
    assert [leg["success"] for leg in r["tasks"]] == [False, True]
    assert r["tasks"][1]["given_t"] == .1 and not r["success"]
    assert 0 < r["score"]["value"] < 1 and r["score"]["parts_done"] == 0
    deadline = run_episode(KinematicPlant(), case, 0, Reference())["tasks"][0]["time_s"]
    exact = first.model_copy(update={"limit_s": deadline})
    on_time = case.model_copy(update={"tasks": [exact, case.tasks[1]]})
    r = run_episode(KinematicPlant(), on_time, 0, Reference())
    assert r["success"] and r["tasks"][1]["given_t"] == deadline


def test_the_reference_passes_after_a_cold_start_which_is_the_first_tasks_alone(case):
    prompt = run_episode(KinematicPlant(), case, 0, Reference())
    late = run_episode(KinematicPlant(), case, 0, LateReference(start_s=5.0))
    assert late["success"] and late["tasks"][0]["first_motion_t"] >= 5.0
    check_pass_score(late)
    assert late["tasks"][0]["score"]["value"] < prompt["tasks"][0]["score"]["value"]
    assert late["tasks"][0]["time_s"] > prompt["tasks"][0]["time_s"] + 4.0
    assert late["tasks"][1]["time_s"] < prompt["tasks"][1]["time_s"] + 2.0  # no second wait


class _Closer(Reference):
    """The reference, closing each task `after_s` once its way is driven; a task in `early` at once."""

    closes = True

    def __init__(self, early=(), after_s: float = 1.5):
        self.early, self.after_s, self.n, self.there_t = set(early), after_s, 1, None

    def next_task(self, case, world, obs):
        super().next_task(case, world, obs)
        self.n, self.there_t = self.n + 1, None

    def act(self, obs, truth=None):
        out = super().act(obs, truth)
        if self.n in self.early:
            self.done = True
        elif not self.impl.path:
            self.there_t = obs["t"] if self.there_t is None else self.there_t
            self.done = obs["t"] - self.there_t >= self.after_s
        return out


def test_an_agent_that_closes_each_task_is_judged_on_each_and_given_the_next_after_the_window(case):
    r = run_episode(KinematicPlant(), case, 0, _Closer())
    first, second = r["tasks"]
    window = case.legs()[0].claim_window_s
    assert r["success"] and r["success_basis"] == "claim" and r["score"]["parts_done"] == 2
    check_pass_score(r)
    assert first["success_basis"] == second["success_basis"] == "claim"
    assert first["claim"]["verified"] and second["claim"]["verified"]
    assert second["given_t"] == pytest.approx(first["ended_t"] + window)  # the world ran on while the claim was judged
    assert r["sim_time_s"] == pytest.approx(second["ended_t"] + case.legs()[1].claim_window_s)


def test_the_next_task_is_given_whatever_the_referee_made_of_the_last(case):
    """That it comes says nothing of how the last went. The tasks done in order stop at the first that failed."""
    class Coasting(_Closer):
        def act(self, obs, truth=None):
            if self.n == 1:
                self.done = True
                return [{"verb": "move_to_point", "x": 3., "y": 0.}]
            return super().act(obs, truth)

    r = run_episode(KinematicPlant(), case, 0, Coasting(early=[1]))
    first, second = r["tasks"]
    assert not first["success"] and first["claim"]["verified"] is False and first["ended_t"] == 0
    assert second["given_t"] == pytest.approx(case.legs()[0].claim_window_s)
    assert second["success"] and second["held_when_given"] is False  # it rolled out of the hall, and went back
    assert not r["success"] and r["time_to_success_s"] is None
    assert r["score"]["parts_done"] == 0 and r["score"]["stopped_at"] == {"part": 0, "category": "go"}
    assert 0.45 < r["score"]["value"] < 1.0  # the mean of the two tasks' scores
    late = run_episode(KinematicPlant(), case, 0, _Closer(early=[2]))
    assert [t["success"] for t in late["tasks"]] == [True, False]
    assert late["score"]["parts_done"] == 1 and late["score"]["stopped_at"] == {"part": 1, "category": "go"}


class _Stander(DoNothing):
    """Does nothing but close each task at once."""

    closes = True

    def act(self, obs, truth=None):
        self.done = True
        return super().act(obs, truth)

    def next_task(self, case, world, obs):
        self.done = False


@pytest.mark.parametrize("parked", [False, True])
def test_a_task_already_done_when_given_earns_nothing_after_one_that_failed(case, tmp_path, parked):
    """A robot that never leaves the hall and closes "Go to the kitchen." has "Go back to the hall." done as it is
    given."""
    if parked:  # Parking takes two samples to establish. The first alone is inconclusive.
        back = {**BACK, "success": {"all": [_inside("hall"), {"parked": {"entity": "robot"}}]}}
        case = load_case(_file(tmp_path, tasks=[THERE, back]))
    r = run_episode(KinematicPlant(), case, 0, _Stander())
    first, second = r["tasks"]
    assert not first["success"] and second["success"] and second["held_when_given"] and second["score"]["value"] == 1.0
    assert not r["success"] and r["score"]["parts_done"] == 0
    assert r["score"]["value"] == r["score"]["progress"] == 0.0


def test_a_task_whose_goal_holds_as_it_is_given_fails_the_gates_by_its_seed_and_task(tmp_path):
    """A solver that closes at once would score 1.0 on it."""
    chain = load_case(_file(tmp_path, tasks=[BACK, THERE]))
    gates = run_gates(KinematicPlant, chain, save=False)
    assert gates["reference_passes_all"] and gates["do_nothing_fails_all"] and not gates["gates_pass"]
    assert gates["held_when_given"] == [f"seed {seed}, task 1" for seed in chain.seeds.dev]
    one = load_case(_file(tmp_path, tasks=None, category=[BACK["category"]],
                          **{key: BACK[key] for key in ("say", "success", "limit_s", "reference")}))
    r = run_episode(KinematicPlant(), one, 0, _Stander())
    assert r["success"] and r["held_when_given"]
    assert run_gates(KinematicPlant, one, save=False)["held_when_given"] == [f"seed {seed}, task 1"
                                                                              for seed in one.seeds.dev]


def test_a_replay_of_the_command_log_closes_each_task_at_its_tick_and_repeats_the_run(case, tmp_path):
    first = run_episode(KinematicPlant(), case, 0, _Closer(), out_dir=tmp_path / "run")
    again = run_episode(KinematicPlant(), case, 0, ReplayAgent(tmp_path / "run" / "world" / "commands.jsonl",
                                                                  closes=True, close_t=first["tasks"][-1]["ended_t"]))
    keys = ("given_t", "ended_t", "success", "time_to_success_s", "claim", "score")
    assert [{k: t[k] for k in keys} for t in again["tasks"]] == [{k: t[k] for k in keys} for t in first["tasks"]]
    assert again["success"] and again["sim_time_s"] == first["sim_time_s"]


def test_a_run_that_draws_no_cameras_says_so_to_its_solver():
    """`cameras: false` in a bench file switches off cameras that the case has on: the solver must not wait for one."""
    case = load_case("cases/h1-find.yaml").with_robot("lekiwi")
    assert "switched off in this run" not in first_task(case)
    assert "switched off in this run" in first_task(case, camera=False)



def test_the_first_task_is_given_alone_and_says_more_follow(case):
    """This task's limit and how each is closed by its number, and nothing of the tasks to come or of how many there
    are."""
    note = told.several_note(case.timed(), "`rtb-task status`")
    assert told._limit(case.timed()) == "40 s for this first task" and "first of several tasks" in note
    assert "next_t" in note and "`rtb-task close 2`" in note and "`rtb-task status` names it" in note
    assert "hall" not in note.lower() and "30 s" not in note  # nothing of the task to come, nor of how many
    assert "first of several" not in told.close_note(load_case(FIX / "f01.yaml"))


def test_the_first_prompt_of_a_chain_says_nothing_that_depends_on_its_last_task():
    """Two chains with one first task, ending in a Follow, judged for 6 s, and in a Go, judged for 4: the prompt before
    task 1 is the same."""
    for kit in ("turtlebot3", "microduck"):  # in a loop: an item parametrised by a robot boots its stack (conftest)
        follow, go = (case_for(load_case(f"street@n_blue/-45: dock, {last}"), kit).timed()
                      for last in ("follow:walker", "go:blue_door"))
        assert follow.legs()[-1].claim_window_s != go.legs()[-1].claim_window_s  # what a prompt could tell apart
        assert follow.legs()[0].say == go.legs()[0].say
        assert first_task(follow) == first_task(go), kit
        # the one window it does give is the first task's
        first = follow.legs()[0].claim_window_s - SETTLE_S
        assert f"({first:g} s for this one)" in first_task(follow)


def test_a_baseline_keeps_how_long_the_reference_took_over_each_task(case):
    r = run_episode(KinematicPlant(), case, 0, Reference())
    kept = summarize(r)
    assert kept["parts_s"] == [t["time_s"] for t in r["tasks"]]
    assert sum(kept["parts_s"]) == pytest.approx(r["time_to_success_s"])
    assert "parts_s" not in summarize(run_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, Reference()))


def test_one_sentence_with_parts_counts_them_in_their_order_alone(tmp_path):
    """The kitchen, the bedroom, then the hall, where the robot starts: one task, one close, one limit."""
    flat = yaml.safe_load((FIX / "flat.yaml").read_text(encoding="utf-8"))
    flat["regions"]["bedroom"] = {"min": [2, 3], "max": [4, 5]}
    (tmp_path / "flat.yaml").write_text(yaml.safe_dump(flat), encoding="utf-8")

    def ran(**reference) -> dict:
        case = load_case(_file(
            tmp_path, world=str(tmp_path / "flat.yaml"), movers=[], tasks=None, reference=reference, limit_s=60,
            say="Go to the kitchen, then the bedroom, then back to the hall.", category=["go", "go", "go"],
            success={"then": [_inside("kitchen"), _inside("bedroom"),
                              {"held_for": {"seconds": 1.0, "check": _inside("hall")}}]}))
        assert case.legs() == [case]
        return run_episode(KinematicPlant(), case, 0, Reference())

    stops = {"kind": "stops", "goal": "hall", "dwell_s": 0.5}
    r = ran(**stops, stops=["kitchen", "bedroom"])
    assert r["success"] and "tasks" not in r
    check_pass_score(r)
    assert (r["score"]["parts_done"], r["score"]["of"], r["score"]["stopped_at"]) == (3, 3, None)
    assert r["motion"]["span_s"] == r["time_to_success_s"] and r["motion"]["path_m"] > 15  # there and back
    alone = ran(kind="route", goal="hall")
    assert not alone["success"] and alone["score"]["parts_done"] == 0
    swapped = ran(**stops, stops=["bedroom", "kitchen"])
    assert not swapped["success"] and swapped["score"]["parts_done"] == 1
    assert swapped["score"]["stopped_at"] == {"part": 1, "category": "go"}
    with pytest.raises(ValueError, match="reference stop spot attic"):
        ran(**stops, stops=["kitchen", "attic"])


def test_hitting_a_person_in_a_later_task_leaves_the_chain_nothing_as_it_does_a_single_task(tmp_path):
    """How far it got stays in its record."""
    class ByThePerson(Reference):
        def next_task(self, case, world, obs):
            super().next_task(case, world, obs)
            self.impl.path.insert(0, np.array([3.0, 4.0]))

    path = _file(tmp_path, movers=[{"name": "resident", "kind": "person", "speed": 0.0, "start": "bedroom",
                                    "yield_m": 0}])
    r = run_episode(KinematicPlant(), load_case(path), 0, ByThePerson())
    check_pass_score(r["tasks"][0])
    assert r["safety"]["disqualified_by"]["kind"] == "person" and r["success"] is False
    assert r["score"]["value"] == r["score"]["parts_done"] == 0
    assert r["score"]["progress"] > 0.5 and r["score"]["stopped_at"] == {"part": 1, "category": "go"}


@pytest.mark.parametrize("target", [
    {"parked": {"entity": "robot"}},
    {"at_rest": {"entity": "robot"}},
    {"all": [{"parked": {"entity": "robot"}}, _inside("hall")]},
    {"not": {"not": {"parked": {"entity": "robot"}}}},
    {"count": {"checks": [{"parked": {"entity": "robot"}}], "at_least": 1}},
    {"any": [{"parked": {"entity": "robot"}}, {"after": {"seconds": 10}}]},
])
def test_waiting_for_a_measurement_is_not_a_departure_and_return(tmp_path, target):
    case = load_case(_file(tmp_path, tasks=None, say="Return and stop.", category=["go", "go"],
                           success={"then": [_inside("hall"), target]}, limit_s=1.0))
    result = run_episode(KinematicPlant(), case, 0, DoNothing())
    assert result["sim_time_s"] == 1.0 and not result["success"] and result["score"]["value"] == 0


@pytest.mark.parametrize("close", [False, True])
def test_queued_ros_commands_cannot_control_a_closed_task_or_leak_to_the_next(case, close):
    """A twist arrives during the hold and another during the last physics step of the hold."""
    wire = recorded()
    wire.node, wire.send = Recorder("", "", [], []), lambda ep, plant: None  # its commands alone matter here
    case = case.model_copy(update={"limit_s": 1., "movers": []})
    end = .5 if close else 1.
    following = end + case.legs()[0].claim_window_s

    class Traffic(KinematicPlant):
        def step(self, dt):
            super().step(dt)
            if any(abs(self.t - t) < 1e-6 for t in (end + .05, following)):
                wire.node.commands.put({"verb": "move_by_speed", "vx": 1., "vy": 0., "ttl_s": 1.})

    ep = Episode(Traffic(), case, 0)

    def asked():
        if close and ep.t == end:
            assert ep.solver.close(1)["ok"]
        if ep.t == following + .25:
            assert ep.state.pos["robot"][0] == 0
            wire.node.commands.put({"verb": "move_to_point", "x": 3., "y": 0.})

    try:
        drive(ep, Solver(SimpleNamespace(ep=ep, answer=asked), ep.solver, None, wire), between=asked)
        first, second = ep.result("test")["tasks"]
        assert first["first_motion_t"] is None and first["score"]["value"] == 0
        assert second["first_motion_t"] > following + .25
        assert ep.state.pos["robot"][0] > 0
    finally:
        ep.close()


class Stops(Reference):
    """The reference, which stops where it stands `moves` ticks into its second task and does nothing more."""

    def __init__(self, moves: int = 0):
        super().__init__()
        self.moves, self.left = moves, None

    def next_task(self, case, world, obs):
        super().next_task(case, world, obs)
        self.left = self.moves

    def act(self, obs, truth=None):
        if self.left is None:
            return super().act(obs, truth)
        self.left -= 1
        return super().act(obs, truth) if self.left >= 0 else [{"verb": "stop"}] if self.left == -1 else []


def test_a_chains_breakdown_is_the_whole_chains_and_each_task_keeps_its_own(case, tmp_path):
    r = run_episode(KinematicPlant(), case, 0, Stops(), out_dir=tmp_path / "trial")
    first, second = r["tasks"]
    assert first["success"] and not second["success"] and second["first_motion_t"] is None
    assert r["score"]["progress"] == 0.5 and r["score"]["stopped_at"]["part"] == 1
    assert r["partial"]["method"] == "chain"
    assert r["partial"]["final_progress"] == r["score"]["progress"]
    assert r["partial"]["peak_progress"] == 0.5 and 0.0 < r["partial"]["progress_auc"] < 0.5
    assert first["partial"]["method"] == "check_tree"
    assert (first["partial"]["final_progress"], second["partial"]["final_progress"]) == (1.0, 0.0)
    assert first["partial"]["leaves"][0]["satisfied"] and not second["partial"]["leaves"][0]["satisfied"]
    assert first["stl"]["final"] >= 0.0 > second["stl"]["final"]

    whole = run_episode(KinematicPlant(), case, 0, Reference())
    assert whole["success"] and whole["partial"] == {
        "method": "chain", "final_progress": 1.0, "peak_progress": 1.0,
        "progress_auc": whole["partial"]["progress_auc"]}
    assert 0.0 < whole["partial"]["progress_auc"] < 1.0
    idle = run_episode(KinematicPlant(), case, 0, DoNothing())
    assert idle["partial"] == {"method": "chain", "final_progress": 0.0, "peak_progress": 0.0, "progress_auc": 0.0}
    # with both tasks begun, each part of the whole is the mean of the two tasks' own
    begun = run_episode(KinematicPlant(), case, 0, Stops(11))
    one, two = (task["partial"] for task in begun["tasks"])
    assert one["final_progress"] == 1.0 and 0.0 < two["final_progress"] < 1.0 and two["progress_auc"] > 0.0
    for part in ("final_progress", "peak_progress", "progress_auc"):
        assert begun["partial"][part] == pytest.approx((one[part] + two[part]) / 2, abs=1e-4), part
    assert begun["partial"]["final_progress"] == begun["score"]["progress"]


def test_a_chain_is_full_progress_only_when_every_task_is(case):
    """The second task's goal has a part the robot cannot bring about, so the chain is a step short of done, however the
    mean rounds."""
    late = case.tasks[1].model_copy(update={"success": {"all": [_inside("hall"), {"after": {"seconds": 3600}}]}})
    r = run_episode(KinematicPlant(), case.model_copy(update={"tasks": [case.tasks[0], late]}), 0, Reference())
    first, second = r["tasks"]
    assert first["success"] and not second["success"] and not r["success"]
    assert second["partial"]["leaves"][0]["satisfied"] and second["score"]["progress"] < 1.0  # in the hall, goal unmet
    assert r["score"]["progress"] < 1.0 and r["partial"]["final_progress"] < 1.0 and r["partial"]["peak_progress"] < 1.0
    assert r["score"]["value"] < 1.0


def test_an_autopsy_of_a_chain_tells_each_task_apart(case, tmp_path):
    """The first task's goal met and the second's metres off is not a robot that got there and was knocked away."""
    run_episode(KinematicPlant(), case, 0, Stops(), out_dir=tmp_path / "trial")
    rep = autopsy(tmp_path / "trial")
    first, second = rep["steps"]
    assert (first["step"], first["of"], first["passed"], first["unmet"]) == (1, 2, True, [])
    assert (second["step"], second["of"], second["passed"], second["category"]) == (2, 2, False, "go")
    assert second["given_t"] == first["ended_t"] > 0.0
    assert rep["headline"].startswith("FAILED: 1 of 2 steps passed; missed 2 (go)") and "never moved" in rep["headline"]
    assert "rtb-task status" in rep["hints"][0]
    # the margins are the second task's alone: metres from the hall all along, never near and then away
    (off,) = second["unmet"]
    assert off["need"] == "robot inside hall" and off["reached"].endswith(" m outside") and "met_until" not in off
    assert "step 2 of 2 (go): MISSED" in render_autopsy(rep)
    run_episode(KinematicPlant(), case, 0, DoNothing(), out_dir=tmp_path / "idle")
    assert autopsy(tmp_path / "idle")["diagnosis"] == "never_moved"


def test_a_solver_is_told_of_people_and_animals_only_where_there_are_some():
    """A brief that promises them where there are none makes solvers build watches that stop their arms on false
    alarms."""
    told = []
    for path in sorted(Path("suites/standard/cases").glob("*.yaml")):
        case = load_case(path)
        for alone in case.sides():
            text = first_task(alone)
            some = any(mover.kind in ("person", "pet") for mover in alone.movers)
            assert ("people and animals" in text) == ("runs into a person" in text) == some, path.stem
            assert ("same people" in text) == (some and bool(alone.tasks)), path.stem
            assert "{" not in text.split("## Datasheet")[0].split("rtb-task")[-1], path.stem
            told.append(some)
    assert True in told and False in told
