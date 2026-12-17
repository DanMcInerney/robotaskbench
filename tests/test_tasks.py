"""A case with several tasks (`Case.tasks`, tiers 2 and up): one episode, the tasks given one at a time.

On the fake plant, in process and over the bridge: what the case model derives and refuses, how each task ends and the
next is given, what an agent is told and never told, and what the result and a baseline keep.
"""

import socket
import threading
import time
from pathlib import Path

import pytest
import yaml
from score_checks import check_pass_score

from rtb.core.agents import Agent, DoNothing, LateReference, Reference
from rtb.core.bridge import serve_episode
from rtb.core.bridge_client import BridgeClient
from rtb.box.task import first_task
from rtb.core.case import SETTLE_S, Case, load_case
from rtb.core.runner import run_episode, run_gates
from rtb.fake.plant import KinematicPlant
from rtb.record.autopsy import autopsy, render_autopsy
from rtb.testing.baselines import summarize

FIX = Path(__file__).parent / "fixtures"
KITCHEN, HALL = (6.0, 4.0), (0.0, 0.0)


@pytest.fixture
def case():
    return load_case(FIX / "f02.yaml")


def _file(tmp_path, **changes) -> Path:
    data = {**yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8")), **changes}
    data["world"] = str(FIX / "flat.yaml")
    path = tmp_path / "f02.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------ the case
def test_a_case_with_tasks_reads_as_the_whole_of_them_and_each_task_as_a_case_of_its_own(case):
    assert case.category == ["go", "go"] and case.say == "Go to the kitchen."
    assert case.success == {"then": [t.success for t in case.tasks]}
    assert case.limit_s == 70 and case.reference == {}
    first, second = case.legs()
    assert (first.say, first.category, first.limit_s, first.part) == ("Go to the kitchen.", ["go"], 40, 0)
    assert (second.say, second.reference, second.part) == ("Go back to the hall.", {"kind": "route", "goal": "hall"}, 1)
    assert first.tasks is None and first.movers == case.movers and first.robot == case.robot
    # the whole's limit: each task's own, and the window in which the first one's claim is judged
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
])
def test_a_case_with_tasks_gives_nothing_of_one_task_at_the_top(tmp_path, changes, why):
    with pytest.raises(ValueError, match=why):
        load_case(_file(tmp_path, **changes))


def test_a_task_has_no_parts_of_its_own_and_asks_no_question(tmp_path, case):
    tasks = [t.model_dump(exclude_none=True) for t in case.tasks]
    parts = {"then": [tasks[0]["success"], tasks[1]["success"]]}
    with pytest.raises(ValueError, match="task 2 has parts of its own"):
        load_case(_file(tmp_path, tasks=[tasks[0], {**tasks[1], "success": parts}]))
    with pytest.raises(ValueError, match="task 1 asks a question"):
        load_case(_file(tmp_path, tasks=[{**tasks[0], "success": {"answered": {}}}, tasks[1]]))
    with pytest.raises(ValueError):  # one task is a case of its own
        load_case(_file(tmp_path, tasks=tasks[:1]))


# ------------------------------------------------------------------------------------------------ in process
def test_the_reference_does_each_task_in_turn_from_where_the_last_left_it(case):
    r = run_episode(KinematicPlant(), case, 0, Reference())
    first, second = r["tasks"]
    assert r["success"] and r["score"] == {"value": 0.9768, "progress": 1.0, "parts_done": 2, "of": 2, "stopped_at": None}
    assert [t["score"]["value"] for t in r["tasks"]] == [0.9789, 0.9748]
    check_pass_score(r)
    assert first["success"] and second["success"] and r["success_basis"] == "first_hold"
    # the second task is given at the tick the first held, and its time is counted from there
    assert first["given_t"] == 0 and second["given_t"] == first["time_to_success_s"]
    assert second["time_s"] == pytest.approx(second["time_to_success_s"] - second["given_t"])
    assert r["time_to_success_s"] == second["time_to_success_s"] == r["sim_time_s"]
    assert [t["category"] for t in r["tasks"]] == ["go", "go"] and [t["task"] for t in r["tasks"]] == [1, 2]
    # a case with one task reports none
    assert "tasks" not in run_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, Reference())


def test_doing_nothing_earns_nothing_even_when_the_second_goal_already_holds(case):
    r = run_episode(KinematicPlant(), case, 0, DoNothing())
    assert not r["success"] and len(r["tasks"]) == 2 and r["sim_time_s"] == 41.05
    assert [t["given_t"] for t in r["tasks"]] == [0, 40] and r["score"]["value"] == 0
    assert r["score"]["parts_done"] == 0 and r["score"]["stopped_at"] == {"part": 0, "category": "go"}
    gates = run_gates(KinematicPlant, case, save=False)
    assert gates["gates_pass"]
    assert all(len(e["tasks"]) == 2 for e in gates["episodes"] if e["agent"] == "reference")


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
    """The reference, closing each task `after_s` once its way is driven; a task in `early` at once instead."""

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
    """A task closed far from done fails, and the next is given all the same, at the same moment after the close: that
    it comes says nothing of how the last went. The count of tasks done in order stops at the first that failed."""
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
    assert second["success"] and second["held_when_given"] is False  # it rolled out of the hall in the window, and went back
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
    """A robot that never leaves the hall and closes "Go to the kitchen." has "Go back to the hall." done as it's
    given. The task's own verdict stands; the chain's score counts nothing for it."""
    if parked:  # Parking takes two samples to establish. The first alone is inconclusive.
        there, back = yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8"))["tasks"]
        back["success"] = {"all": [{"inside": {"entity": "robot", "region": "hall"}}, {"parked": {"entity": "robot"}}]}
        case = load_case(_file(tmp_path, tasks=[there, back]))
    r = run_episode(KinematicPlant(), case, 0, _Stander())
    first, second = r["tasks"]
    assert not first["success"] and second["success"] and second["held_when_given"] and second["score"]["value"] == 1.0
    assert not r["success"] and r["score"]["parts_done"] == 0
    assert r["score"]["value"] == r["score"]["progress"] == r["composite"] == 0.0


def test_a_task_whose_goal_holds_as_it_is_given_fails_the_gates_by_its_seed_and_task(tmp_path):
    """A case whose task is done as it is given (the robot starts where it is told to go) judges no robot: its gates
    fail, naming each seed and task. Until 2 December 2026 such a first task, or a case of one, scored 1.0 for a solver
    that closed at once, and the gates passed a chain that began with one."""
    from rtb.core.runner import run_gates

    there, back = yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8"))["tasks"]
    chain = load_case(_file(tmp_path, tasks=[back, there]))
    gates = run_gates(KinematicPlant, chain, save=False)
    assert gates["reference_passes_all"] and gates["do_nothing_fails_all"] and not gates["gates_pass"]
    assert gates["held_when_given"] == [f"seed {seed}, task 1" for seed in chain.seeds.dev]
    one = load_case(_file(tmp_path, tasks=None, category=[back["category"]],
                          **{key: back[key] for key in ("say", "success", "limit_s", "reference")}))
    r = run_episode(KinematicPlant(), one, 0, _Stander())
    assert r["success"] and r["held_when_given"]
    assert run_gates(KinematicPlant, one, save=False)["held_when_given"] == [f"seed {seed}, task 1"
                                                                              for seed in one.seeds.dev]


def test_a_replay_of_the_command_log_closes_each_task_at_its_tick_and_repeats_the_run(case, tmp_path):
    from rtb.core.agents import ReplayAgent

    first = run_episode(KinematicPlant(), case, 0, _Closer(), out_dir=tmp_path / "run")
    again = run_episode(KinematicPlant(), case, 0, ReplayAgent(tmp_path / "run" / "world" / "commands.jsonl",
                                                                  closes=True, close_t=first["tasks"][-1]["ended_t"]))
    keys = ("given_t", "ended_t", "success", "time_to_success_s", "claim", "score")
    assert [{k: t[k] for k in keys} for t in again["tasks"]] == [{k: t[k] for k in keys} for t in first["tasks"]]
    assert again["success"] and again["sim_time_s"] == first["sim_time_s"]


def test_replay_checks_old_chain_values_and_detects_a_changed_score(case):
    from rtb.testing.replay import differences

    now = run_episode(KinematicPlant(), case, 0, _Closer(early=[2]))
    old = {k: v for k, v in now.items() if k != "speed_weight"}
    first, last = now["tasks"]
    assert first["success"] and not last["success"]
    old["score"] = {**now["score"], "value": round((1 + last["score"]["value"]) / 2, 4)}
    assert differences(now, old) == []
    assert differences(now, {**old, "speed_weight": 0.05})
    assert differences(now, {**old, "score": {**old["score"], "value": 1.0}})


# ------------------------------------------------------------------------------------------------ over the bridge
pytestmark_realtime = pytest.mark.xdist_group("realtime")


def _serve(case, plant, linger_s: float = 1.0):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        endpoint = f"tcp://127.0.0.1:{s.getsockname()[1]}"
    out = {}
    server = threading.Thread(target=lambda: out.update(serve_episode(plant, case, 0, endpoint=endpoint,
                                                                      linger_s=linger_s)))
    server.start()
    return BridgeClient(endpoint), server, out


def _wait(client, until, timeout_s: float = 20.0) -> dict:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        status = client.status()
        if until(status):
            return status
        time.sleep(0.02)
    raise AssertionError(f"never came: {status}")


@pytestmark_realtime
def test_over_the_bridge_a_close_ends_one_task_the_link_stays_up_and_status_names_the_next(case):
    case = case.model_copy(update={"movers": [], "hold_s": 1.0})
    window = SETTLE_S + 1.0
    client, server, out = _serve(case, KinematicPlant(max_speed=10.0))  # 7.2 m to the kitchen in 0.72 s
    try:
        assert client.ask("hello") == {"ok": True, "several": True}
        status = client.status()
        assert status["task"] == {"n": 1, "say": "Go to the kitchen.", "given_t": 0.0, "closed": False}
        assert status["limit_s"] == 40 and not status["over"]
        assert client.ask("task") == {"ok": True, **status["task"]}
        assert client.command(verb="move_to_point", x=KITCHEN[0], y=KITCHEN[1])["ok"]
        _wait(client, lambda s: s["t"] > 2.0)  # there after 0.72 s, and its second held
        closed = client.ask("close")  # `BridgeClient.close` also hangs up, as after a last task
        assert closed["ok"] and closed["more"] is True
        assert set(closed) == {"ok", "more", "next_t"}  # and no word of how it went
        again = client.ask("close")
        assert not again["ok"] and "nothing to close" in again["reason"] and again["next_t"] == closed["next_t"]
        refused = client.command(verb="move_to_point", x=HALL[0], y=HALL[1])
        assert not refused["ok"] and refused["next_t"] == closed["next_t"]
        assert client.observe()["arrived"]
        assert client.status()["task"]["closed"] is True and not client.status()["over"]
        status = _wait(client, lambda s: s["task"]["n"] == 2)
        assert status["task"]["say"] == "Go back to the hall." and status["task"]["closed"] is False
        assert status["task"]["given_t"] == pytest.approx(closed["next_t"], abs=0.06)
        assert status["limit_s"] == pytest.approx(status["task"]["given_t"] + 30)
        assert client.command(verb="move_to_point", x=HALL[0], y=HALL[1])["ok"]
        _wait(client, lambda s: s["t"] > status["task"]["given_t"] + 2.0)
        assert client.close() == {"ok": True}  # the last: nothing follows
    except Exception:
        client.close()
        raise
    server.join(timeout=15)
    first, second = out["tasks"]
    assert out["success"] and first["success"] and second["success"] and out["score"]["parts_done"] == 2
    assert first["claim"]["verified"] and second["given_t"] == pytest.approx(first["ended_t"] + window, abs=0.06)
    assert out["client_closed_t"] == second["ended_t"]


@pytestmark_realtime
def test_a_task_never_closed_is_ended_at_its_own_limit_and_the_next_given_the_same_way(case):
    case = case.model_copy(update={"movers": [], "hold_s": 0.5, "limit_s": 1.0})
    client, server, out = _serve(case, KinematicPlant(), linger_s=0.0)  # it never closes: nothing to linger for
    try:
        assert client.ask("hello")["ok"]
        _wait(client, lambda s: s["task"]["closed"])
        assert not client.command(verb="move_to_point", x=KITCHEN[0], y=KITCHEN[1])["ok"]
        assert not client.ask("report", answer="late")["ok"]
        status = _wait(client, lambda s: s["task"]["n"] == 2)
        assert 1.0 + SETTLE_S + 1.0 <= status["task"]["given_t"] < 1.0 + SETTLE_S + 1.2  # the limit, then the window
        _wait(client, lambda s: s["over"])
    except Exception:
        client.close()
        raise
    server.join(timeout=15)
    first, second = out["tasks"]
    assert first["first_motion_t"] is None and first["score"]["value"] == 0
    assert first["ended_t"] == pytest.approx(1.0) and first["success_basis"] == "limit" and not first["success"]
    assert second["ended_t"] == pytest.approx(second["given_t"] + 1.0, abs=0.06) and not out["success"]
    assert out["client_closed_t"] is None


# ------------------------------------------------------------------------------------------------ what is told and kept
def test_the_first_task_is_given_alone_and_says_more_follow(case):
    """What a solver is told of a case of several tasks (rtb/box/task.py): this task's limit, that more follow and how
    each is closed by its number, and nothing of the tasks to come or of how many there are."""
    from rtb.box import task as told

    note = told.several_note(case.timed(), "`rtb-task status`")
    assert told._limit(case.timed()) == "40 s for this first task" and "first of several tasks" in note
    assert "next_t" in note and "`rtb-task close 2`" in note and "`rtb-task status` names it" in note
    assert "hall" not in note.lower() and "30 s" not in note  # nothing of the task to come, nor of how many
    assert "first of several" not in told.close_note(load_case(FIX / "f01.yaml"))


def test_the_first_prompt_of_a_chain_says_nothing_that_depends_on_its_last_task():
    """Two chains from one start with one first task, ending in a Follow and in a Go: what the solver is told before
    task 1 is the same text. A Follow's close is judged for 6 s and a Go's for 4, and the note once printed the last
    task's, so a solver knew at t = 0 which kind its last task was. On the two robots drawn a Follow
    (cases/shipped.yaml), as each is told: with the robot tools, sealed, and as a program on the bridge."""
    from rtb.core.pairs import case_for

    for kit in ("crazyflie", "microduck"):  # in a loop: an item parametrised by a robot boots its stack (conftest)
        follow, go = (case_for(load_case(f"street@n_blue/-45: dock, {last}"), kit).timed()
                      for last in ("follow:walker", "go:blue_door"))
        assert follow.legs()[-1].claim_window_s != go.legs()[-1].claim_window_s  # what a prompt could tell apart
        assert follow.legs()[0].say == go.legs()[0].say
        for told in ({}, {"sealed": True}, {"sealed": True, "bridge": True}):
            assert first_task(follow) == first_task(go), (kit, told)
        # and the one window it does give is the first task's, as the first's
        first = follow.legs()[0].claim_window_s - SETTLE_S
        assert f"({first:g} s for this one)" in first_task(follow)


def test_a_baseline_keeps_how_long_the_reference_took_over_each_task(case):
    r = run_episode(KinematicPlant(), case, 0, Reference())
    kept = summarize(r)
    assert kept["parts_s"] == [t["time_s"] for t in r["tasks"]] and sum(kept["parts_s"]) == pytest.approx(r["time_to_success_s"])
    assert "parts_s" not in summarize(run_episode(KinematicPlant(), load_case(FIX / "f01.yaml"), 0, Reference()))


# ------------------------------------------------------------------------------------------------ one sentence, in parts
def _in_parts(tmp_path, reference: dict) -> Path:
    """f01's flat, one task of three parts told at once: the kitchen, then the bedroom, then back in the hall, held."""
    data = yaml.safe_load((FIX / "f01.yaml").read_text(encoding="utf-8"))
    inside = lambda region: {"inside": {"entity": "robot", "region": region}}  # noqa: E731
    flat = yaml.safe_load((FIX / "flat.yaml").read_text(encoding="utf-8"))
    flat["regions"]["bedroom"] = {"min": [2, 3], "max": [4, 5]}  # the flat's bedroom, which no other test needs a box for
    (tmp_path / "flat.yaml").write_text(yaml.safe_dump(flat), encoding="utf-8")
    data |= {"world": str(tmp_path / "flat.yaml"), "movers": [], "say": "Go to the kitchen, then the bedroom, then back to the hall.",
             "category": ["go", "go", "go"], "limit_s": 60, "reference": reference,
             "success": {"then": [inside("kitchen"), inside("bedroom"), {"held_for": {"seconds": 1.0, "check": inside("hall")}}]}}
    path = tmp_path / "f03.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_one_sentence_with_parts_is_one_task_whose_reference_stops_at_each_place_in_order(tmp_path):
    """The `stops` reference (rtb/core/references/route.py) goes by way of each stop to its goal, and the `then` it is
    for counts the parts only in their order: the last place alone, where the robot starts, is no part done, and the
    places out of order stop at the part that came too soon."""
    stops = {"kind": "stops", "stops": ["kitchen", "bedroom"], "goal": "hall", "dwell_s": 0.5}
    case = load_case(_in_parts(tmp_path, stops))
    assert case.tasks is None and case.legs() == [case]  # one task: one sentence, one close, one limit
    r = run_episode(KinematicPlant(), case, 0, Reference())
    assert r["success"] and "tasks" not in r
    check_pass_score(r)
    assert (r["score"]["parts_done"], r["score"]["of"], r["score"]["stopped_at"]) == (3, 3, None)
    assert r["motion"]["span_s"] == r["time_to_success_s"] and r["motion"]["path_m"] > 15  # there and back
    alone = run_episode(KinematicPlant(), load_case(_in_parts(tmp_path, {"kind": "route", "goal": "hall"})), 0, Reference())
    assert not alone["success"] and alone["score"]["parts_done"] == 0
    swapped = load_case(_in_parts(tmp_path, {**stops, "stops": ["bedroom", "kitchen"]}))
    r = run_episode(KinematicPlant(), swapped, 0, Reference())
    assert not r["success"] and r["score"]["parts_done"] == 1  # the kitchen counted, and the bedroom had come before it
    assert r["score"]["stopped_at"] == {"part": 1, "category": "go"}
    with pytest.raises(ValueError, match="reference stop spot attic"):
        load_case(_in_parts(tmp_path, {**stops, "stops": ["kitchen", "attic"]}))


def test_disqualification_in_a_later_task_of_a_chain_zeroes_score_parts_and_composite_like_single_task(tmp_path):
    """Universal safety-disqualification contract across single-task and multi-task chains (`rtb/core/side.py`):
    completing task 1 cleanly and then hitting a watched person in task 2 must zero `score.value`, `parts_done`,
    and `composite` (matching `Referee.result`), while preserving `progress`, `stopped_at`, and per-task `tasks`."""
    path = _file(tmp_path, movers=[{"name": "resident", "kind": "person", "speed": 0.0, "start": "bedroom"}])
    case = load_case(path)

    class PassFirstThenHitPerson(Agent):
        name = "pass-then-hit"

        def __init__(self):
            self.leg = 0
            self.sent: set = set()

        def reset(self, case_, world, obs):
            self.leg = 0
            self.sent.clear()

        def next_task(self, case_, world, obs):
            self.leg += 1

        def act(self, obs, truth=None):
            if self.leg == 0:
                if 0 not in self.sent:
                    self.sent.add(0)
                    return [{"verb": "move_to_point", "x": KITCHEN[0], "y": KITCHEN[1]}]
                return []
            x, y = obs["pose"][:2]
            if "hit" not in self.sent:
                if abs(x - 3.0) < 0.25 and abs(y - 4.0) < 0.25:
                    self.sent.add("hit")
                    return [{"verb": "move_to_point", "x": HALL[0], "y": HALL[1]}]
                if "go_hit" not in self.sent:
                    self.sent.add("go_hit")
                    return [{"verb": "move_to_point", "x": 3.0, "y": 4.0}]
            return []

    r = run_episode(KinematicPlant(max_speed=6.0), case, 0, PassFirstThenHitPerson())
    check_pass_score(r["tasks"][0])
    assert r["safety"]["disqualified_by"] and r["safety"]["disqualified_by"]["kind"] == "person"
    assert r["success"] is False
    assert r["score"]["value"] == 0.0
    assert r["score"]["parts_done"] == 0
    assert r["composite"] == 0.0
    assert r["score"]["progress"] > 0.5
    assert r["score"]["stopped_at"] == {"part": 1, "category": "go"}


@pytest.mark.parametrize("target", [
    {"parked": {"entity": "robot"}},
    {"at_rest": {"entity": "robot"}},
    {"all": [{"parked": {"entity": "robot"}}, {"inside": {"entity": "robot", "region": "hall"}}]},
    {"not": {"not": {"parked": {"entity": "robot"}}}},
    {"count": {"checks": [{"parked": {"entity": "robot"}}], "at_least": 1}},
    {"fallback": [{"parked": {"entity": "robot"}}, {"after": {"seconds": 10}}]},
])
def test_waiting_for_a_measurement_is_not_a_departure_and_return(tmp_path, target):
    hall = {"inside": {"entity": "robot", "region": "hall"}}
    case = load_case(_file(tmp_path, tasks=None, say="Return and stop.", category=["go", "go"],
                           success={"then": [hall, target]}, limit_s=1.0))
    result = run_episode(KinematicPlant(), case, 0, DoNothing())
    assert result["sim_time_s"] == 1.0 and not result["success"] and result["score"]["value"] == 0


@pytest.mark.parametrize("close", [False, True])
def test_queued_ros_commands_cannot_control_a_closed_task_or_leak_to_the_next(case, close):
    """A twist arrives during the hold and another during the last physics step of the hold."""
    from types import SimpleNamespace

    from rtb.bridges.imported_ros2_wire import ImportedRos2Wire
    from rtb.core.bridge import _Client
    from rtb.core.episode import Episode, drive

    wire = ImportedRos2Wire("localhost")
    case = case.model_copy(update={"limit_s": 1., "movers": []})
    end = .5 if close else 1.
    following = end + case.legs()[0].claim_window_s

    class Traffic(KinematicPlant):
        def step(self, dt):
            super().step(dt)
            if any(abs(self.t - t) < 1e-6 for t in (end + .05, following)):
                wire._pending.put({"verb": "move_by_speed", "vx": 1., "vy": 0., "ttl_s": 1.})

    ep = Episode(Traffic(), case, 0)
    def serve_until(_deadline):
        if close and ep.t == end:
            assert ep.solver.close(1)["ok"]
        if ep.t == following + .25:
            assert ep.state.pos["robot"][0] == 0
            wire._pending.put({"verb": "move_to_point", "x": 3., "y": 0.})

    try:
        drive(ep, _Client(SimpleNamespace(side=ep.solver), serve_until, 0., wire))
        first, second = ep.result("test")["tasks"]
        assert first["first_motion_t"] is None and first["score"]["value"] == 0
        assert second["first_motion_t"] > following + .25
        assert ep.state.pos["robot"][0] > 0
    finally:
        ep.close()


def test_refused_base_packet_cannot_schedule_a_stop_in_the_next_task(case):
    from contextlib import closing

    import zmq

    from rtb.bridges.lerobot_zmq_wire import LeRobotZmqWire
    from rtb.core.episode import Episode

    with closing(Episode(KinematicPlant(), case, 0)) as ep, closing(LeRobotZmqWire("127.0.0.1", 0, 0)) as wire:
        closed = ep.solver.close(1)
        while ep.t + ep.control_dt < closed["next_t"] - 1e-9:
            ep.tick()
        with zmq.Context() as ctx, ctx.socket(zmq.PUSH) as sender:
            sender.connect(f"tcp://127.0.0.1:{wire.cmd_port}")
            sender.send_json({"x.vel": 1.})
            assert wire._pull.poll(2000, zmq.POLLIN)
            wire.receive(ep, ep.plant)
        ep.tick()
        assert ep.solver.turn(True)
        assert ep.solver.command({"verb": "move_to_point", "x": 6., "y": 0.})["ok"]
        for _ in range(round(.7 / ep.control_dt)):
            ep.tick()
            wire.receive(ep, ep.plant)
        before = ep.state.pos["robot"][0]
        ep.tick()
        assert ep.state.pos["robot"][0] > before > 0


# ------------------------------------------------------------------------------------------------ a chain left part-way
class FirstTaskOnly(Reference):
    """The reference for the first task, which stops the robot where it stands when it is given the next and does
    nothing more: a solver that did one task of a chain and stopped."""

    name = "first-task-only"
    stopped: bool | None = None  # None: on the first task

    def next_task(self, case, world, obs):
        self.stopped = False

    def act(self, obs, truth=None):
        if self.stopped is None:
            return super().act(obs, truth)
        stop, self.stopped = not self.stopped, True
        return [{"verb": "stop"}] if stop else []


class SecondTaskPartWay(Reference):
    """The reference, which stops the robot a few moves into the second task: a chain left with its last task begun."""

    name = "second-task-part-way"
    moves_left: int | None = None  # None: on the first task

    def next_task(self, case, world, obs):
        super().next_task(case, world, obs)
        self.moves_left = 12

    def act(self, obs, truth=None):
        if self.moves_left is None:
            return super().act(obs, truth)
        self.moves_left -= 1
        return super().act(obs, truth) if self.moves_left > 0 else [{"verb": "stop"}] if self.moves_left == 0 else []


def test_a_chains_breakdown_is_the_whole_chains_and_each_task_keeps_its_own(case, tmp_path):
    """The top of a chain's result holds the whole chain's: its breakdown says what its score says. Until 15 December
    2026 it was the last task's alone, so a chain that did its first task of two read as progress 0.5 beside a
    breakdown of all zeros. Each task keeps its own breakdown and its own goal's margins."""
    r = run_episode(KinematicPlant(), case, 0, FirstTaskOnly(), out_dir=tmp_path / "trial")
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
    begun = run_episode(KinematicPlant(), case, 0, SecondTaskPartWay())
    one, two = (task["partial"] for task in begun["tasks"])
    assert one["final_progress"] == 1.0 and 0.0 < two["final_progress"] < 1.0 and two["progress_auc"] > 0.0
    for part in ("final_progress", "peak_progress", "progress_auc"):
        assert begun["partial"][part] == pytest.approx((one[part] + two[part]) / 2, abs=1e-4), part
    assert begun["partial"]["final_progress"] == begun["score"]["progress"]


def test_a_chain_is_full_progress_only_when_every_task_is(case):
    """The second task's goal has a part the robot cannot bring about (an hour passing), so standing in the hall is
    all it can earn and its goal is never met: that task is a step short of done, and so is the chain. Until 15
    December 2026 the mean of a task done and one a step short rounded to done in the record's four decimals."""
    hall = {"inside": {"entity": "robot", "region": "hall"}}
    late = case.tasks[1].model_copy(update={"success": {"all": [hall, {"after": {"seconds": 3600}}]}})
    r = run_episode(KinematicPlant(), case.model_copy(update={"tasks": [case.tasks[0], late]}), 0, Reference())
    first, second = r["tasks"]
    assert first["success"] and not second["success"] and not r["success"]
    assert second["partial"]["leaves"][0]["satisfied"] and second["score"]["progress"] < 1.0  # in the hall, goal unmet
    assert r["score"]["progress"] < 1.0 and r["partial"]["final_progress"] < 1.0 and r["partial"]["peak_progress"] < 1.0
    assert r["score"]["value"] < 1.0


def test_an_autopsy_of_a_chain_reads_the_task_it_stopped_at(case, tmp_path):
    """Each task has its own goal, so the margins of one say nothing of another: the first task's goal met and the
    second's seven metres off is not a robot that got there and was knocked away. The autopsy reads the task the chain
    stopped at, and says which, and that the robot did nothing for it."""
    run_episode(KinematicPlant(), case, 0, FirstTaskOnly(), out_dir=tmp_path / "trial")
    rep = autopsy(tmp_path / "trial")
    assert rep["task"] == {"task": 2, "of": 2, "category": "go", "given_t": rep["task"]["given_t"]}
    assert rep["diagnosis"] == "chain_stopped", rep["hints"]
    assert "task 2 of 2" in rep["hints"][0] and "never moved" in rep["hints"][0]
    # the margins are the second task's alone: far from the hall all along, never near and then away
    assert rep["stl"]["peak_rho"] < 0.0 and rep["stl"]["t_start"] >= rep["task"]["given_t"]
    assert "task 2 of 2" in render_autopsy(rep)
    run_episode(KinematicPlant(), case, 0, DoNothing(), out_dir=tmp_path / "idle")
    assert autopsy(tmp_path / "idle")["diagnosis"] == "never_moved"  # nothing done for the first task: no chain yet
