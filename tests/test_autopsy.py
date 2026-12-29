"""`rtb autopsy` (rtb/record/autopsy.py): its first lines say how a trial ended and why, as its record shows. Most
of the trials here are written by hand, one for each way a run ends."""

from __future__ import annotations

import gzip
import json
from contextlib import closing

import pytest

from rtb.__main__ import main
from rtb.core.agents import Agent, DoNothing, Reference
from rtb.core.case import Case, load_case
from rtb.core.runner import run_episode
from rtb.exits import Exit
from rtb.fake.plant import KinematicPlant
from rtb.mujoco.plant import MujocoPlant
from rtb.places import PlaceDefinition, SurfaceSpec, save_place_world
from rtb.record.autopsy import autopsy
from rtb.record.said import account
from rtb.robots.importer import import_robot
from rtb.testing.cheaters import InstantDone

CUP = {"name": "red_cup", "shape": "cup", "size": [0.06, 0.09], "mass": 0.2, "at": "hall"}
IN, REST, UPRIGHT = "inside(red_cup,kitchen)", "at_rest(red_cup<0.02)", "upright(red_cup<=25deg)"
CARRY = {"all": [{"inside": {"entity": "red_cup", "region": "kitchen"}},
                 {"at_rest": {"entity": "red_cup"}}]}
GO = {"inside": {"entity": "robot", "region": "kitchen"}}
MOTION = {"path_m": 8.0, "span_s": 60.0, "stood_s": 41.0, "longest_stand_s": 22.0}


def write(folder, goals, rows=(), trace=(), frames=(), movers=(), ran=None, wrapper=None, **result):
    """A trial of `goals`, one for each task: `rows` are (t, leaves) or (t, leaves, task), `trace` (t, positions)."""
    case = {"id": "by-hand", "engine": "fake", "world": "tests/fixtures/flat.yaml",
            "seeds": {"dev": [0], "test": [100]}, "robot": {"name": "point", "spawn": "hall"},
            "objects": [CUP], "movers": list(movers)}
    asked = [{"say": "Do it.", "category": "go", "success": goal, "limit_s": 60} for goal in goals]
    case |= {**asked[0], "category": ["go"]} if len(goals) == 1 else {"tasks": asked}
    by = f"-{next(iter(result['sides']))}" if "sides" in result else ""
    lines = {f"predicates{by}": [{"t": r[0], "leaves": r[1], **({"task": r[2]} if len(r) > 2 else {})} for r in rows],
             "trace": [{"t": t, "pos": pos} for t, pos in trace]}
    (folder / "world").mkdir(parents=True)
    (folder / "trial.json").write_text(json.dumps({"case": case, "seed": 0}))
    for name, kept in lines.items():
        (folder / "world" / f"{name}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in kept))
    (folder / "world/physics.bin").write_bytes(gzip.compress("".join(json.dumps(f) + "\n" for f in frames).encode()))
    if ran:
        (folder / "robot").mkdir()
        (folder / "robot/realtime.json").write_text(json.dumps(ran))
    if wrapper:
        (folder / "result.json").write_text(json.dumps(wrapper))
    (folder / "world/result.json").write_text(json.dumps({
        "case": "by-hand", "robot": "point", "seed": 0, "success": False, "success_basis": "limit", "limit_s": 60.0,
        "first_motion_t": 0.5, "sim_time_s": 63.0, "score": {"value": 0.1, "progress": 0.1}, **result}))
    return folder


@pytest.fixture
def told(capsys):
    """The lines `rtb autopsy` prints before the trial's own name, without their indent."""
    def read(folder):
        assert main(["autopsy", str(folder)]) == Exit.PASSED
        out = capsys.readouterr().out
        return [line.strip() for line in out[:out.index("  trial: ")].splitlines()]
    return read


def claim(t, outcome, lost=None):
    return {"success_basis": "claim", "claim": {"t": t, "held_at_close": outcome == "broken", "outcome": outcome,
                                                "stopped_holding_t": lost or t + 1.0, "verified": False}}


def still(t0, t1, **pos):
    return [(round(t0 + i / 10, 1), pos) for i in range(round((t1 - t0) * 10))]


def test_a_run_that_reached_its_limit_says_what_was_missing_and_how_it_lost_what_it_carried(tmp_path, told):
    """The dropped cup is the cause, not the good grasp before it, and a robot touching what it carries is no stall. A
    limit is judged a second after it, so what comes later does not count."""
    goal = {"then": [CARRY, {"inside": {"entity": "robot", "region": "hall"}}]}
    held = {"contact(robot,red_cup)": 0.01, REST: -0.1}
    rows = [(t / 10, {IN: -5.0 + t / 100, **held}) for t in [*range(40, 43), *range(150, 296)]]
    rows += [(t / 10, {IN: -2.4 if t <= 610 else -1.0, "contact(robot,red_cup)": -1.0, REST: 0.02})
             for t in range(296, 630)]
    trace = still(4, 5, robot=[2, 0, 0], hand=[2.9, 0, 0.1], red_cup=[3, 0, 0])
    trace += still(5, 29.6, robot=[3, 0, 0], hand=[3.2, 0, 0.35], red_cup=[3.2, 0, 0.3])
    trace += still(29.6, 60, robot=[4, 0, 0], hand=[4.2, 0, 0.35], red_cup=[3.3, 0, 0.02])
    grip = [{"t": 60 + i / 20, "contacts": [{"g1": "robot/jaw", "g2": "object/red_cup/geom", "fn": 9.0}],
             "actuators": {"jaw": {"sat": 1.0, "velocity": 0.0, "force": 5.0}}} for i in range(60)]
    lines = told(write(tmp_path / "t", [goal], rows, trace, grip, client_closed_late_t=62.45))
    assert lines == [
        "FAILED: reached its 60 s limit with the goal not met; the solver closed 2.45 s too late.",
        "not met: red_cup inside kitchen: 2.40 m outside; best 2.05 m outside at 29.5 s",
        "not reached: robot inside hall",
        "4.2 s: red_cup was knocked and went 36 cm", "29.5 s: red_cup left the hand and fell 28 cm"]


def test_a_thing_that_fell_untouched_is_told_with_all_who_stood_by_it_and_one_put_down_is_not(tmp_path, told):
    """The robot nearest to it need not be who hit it: a person within reach of it is named too."""
    walker = {"name": "walker", "kind": "person", "speed": 1.0, "schedule": [[0, "hall"]]}
    rows = [(t, {IN: -4.0, REST: 0.02}) for t in range(1, 62)]
    by = {"robot": [0, 0, 0], "walker": [0.4, 0.3, 0.2], "cat": [5, 0, 0]}
    fall = still(0, 40, **by, red_cup=[0.3, 0, 0.3]) + still(40, 60, **by, red_cup=[1, 0, 0])
    fell = write(tmp_path / "fell", [CARRY], rows, fall, movers=[walker])
    assert told(fell)[2] == "39.5 s: red_cup fell 30 cm, with walker 0.3 m and robot 0.4 m from it"
    arm = {"robot": [1, 0, 0], "hand": [0.3, 0.2, 0.3]}  # its foot is far from what its hand is beside
    fall = still(0, 40, **arm, red_cup=[0.3, 0, 0.3]) + still(40, 60, **arm, red_cup=[0.6, 0, 0])
    assert told(write(tmp_path / "arm", [CARRY], rows, fall))[2] == "39.5 s: red_cup fell 30 cm, with robot 0.2 m from it"
    height = [max(0.0, 0.5 - t / 50) for t in range(100)]
    down = [(t / 10, {"robot": [0, 0, 0], "hand": [0.3, 0, z + 0.1], "red_cup": [0.3, 0, z]})
            for t, z in enumerate(height)]
    assert len(told(write(tmp_path / "down", [CARRY], rows, down))) == 2


def test_a_close_with_the_goal_not_met_is_told_from_one_that_lost_it(tmp_path, told):
    """A close is the only way on from a step: it is no claim of success. What had been met is told with its end."""
    rows = [(t, {IN: 0.1 if 10 <= t <= 20 else -0.6, REST: 0.02}) for t in range(1, 33)]
    assert told(write(tmp_path / "unmet", [CARRY], rows, **claim(30.0, "unmet"))) == [
        "FAILED: closed by the solver at 30 s with the goal not met.",
        "not met: red_cup inside kitchen: 60 cm outside; best 10 cm inside at 10 s; met until 20 s"]
    late = write(tmp_path / "late", [CARRY], rows, time_to_success_s=10.0, **claim(30.0, "unmet"))
    assert told(late)[0] == "FAILED: closed by the solver at 30 s with the goal not met; it was first met at 10 s."
    assert autopsy(late)["diagnosis"] == "claim_unmet"
    away = [(t / 10, {IN: -0.5 - t / 1000, REST: 0.02}) for t in range(1, 311)]
    assert told(write(tmp_path / "away", [CARRY], away, **claim(30.0, "unmet")))[1:] == [
        "not met: red_cup inside kitchen: 81 cm outside; nearest as the step began, 50.1 cm outside"]
    rows = [(t, {IN: 0.1 if t < 33 else -0.2, REST: 0.02}) for t in range(1, 35)]
    lost = write(tmp_path / "lost", [CARRY], rows, **claim(30.0, "broken", 33.0))
    assert told(lost)[:2] == ["FAILED: met, closed by the solver at 30 s, and lost at 33 s.",
                              "not met: red_cup inside kitchen: 20 cm outside; met until 32 s"]
    assert autopsy(lost)["diagnosis"] == "claim_broken"


def test_a_pass_says_what_it_hit_and_that_it_was_never_closed(tmp_path, told):
    trace = [(t / 10, {"robot": [t / 10 * 1.5, 0, 0]}) for t in range(100)]
    wall = [{"t": 5.0, "contacts": [{"g1": "robot/bumper", "g2": "place/hall/wall_1_0", "fn": 30.0},
                                    {"g1": "robot/wheel", "g2": "floor", "fn": 90.0}]}]
    done = {"success": True, "time_to_success_s": 40.0, "score": {"value": 0.95, "progress": 1.0}}
    folder = write(tmp_path / "hit", [GO], [(40.0, {"inside(robot,kitchen)": 0.2})], trace, wall, **done,
                   safety={"static_bumps": [5.0, 7.0], "contacts": [{"t": 8.0, "with": "cat", "kind": "pet"}]})
    assert told(folder) == [
        "PASSED: goal met at 40 s, and never closed, so it ran on to its 60 s limit; 3 collisions on the way.",
        "5 s: robot hit the wall of hall at 1.5 m/s", "7 s: robot hit a wall or furniture at 1.5 m/s",
        "8 s: robot hit cat (pet) at 1.5 m/s"]
    clean = write(tmp_path / "clean", [GO], **{**done, "success_basis": "claim"},
                  wrapper={"valid": True, "result": {"success": False}})  # the world's own word counts
    assert told(clean) == ["PASSED: goal met at 40 s."]


def test_every_step_of_a_chain_is_told_and_only_the_missed_ones_with_their_own_events(tmp_path, told):
    """Two of four missed: neither the first miss alone nor another step's margins, counted from 1."""
    def step(i, ok, basis="claim", **more):
        return {"task": i, "category": "go", "given_t": 20.0 * (i - 1), "ended_t": 20.0 * i, "limit_s": 20.0,
                "success": ok, "success_basis": basis, "first_motion_t": 1.0, "motion": {}, **more}
    tasks = [step(1, True, time_to_success_s=18.0),
             step(2, False, "limit", motion={"path_m": 1.0, "span_s": 20.0, "stood_s": 15.0, "longest_stand_s": 12.0}),
             step(3, True, time_to_success_s=40.5, held_when_given=True),
             step(4, False, **claim(80.0, "unmet"))]
    leaf = "inside(robot,kitchen)"
    rows = [(t, {leaf: {1: 0.5, 2: -3.0, 3: 0.5, 4: -0.4}[1 + int(t // 20)]}, 1 + int(t // 20)) for t in range(80)]
    trace = [(t / 10, {"robot": [0.1 * t, 0, 0]}) for t in range(800)]
    folder = write(tmp_path / "chain", [GO] * 4, rows, trace, tasks=tasks, sim_time_s=83.0,
                   safety={"static_bumps": [50.0]}, score={"value": 0.4, "progress": 0.5, "of": 4, "parts_done": 1})
    assert told(folder) == [
        "FAILED: 2 of 4 steps passed; missed 2 (go), 4 (go).",
        "step 1 of 4 (go): passed: met at 18 s",
        "step 2 of 4 (go): MISSED: reached its 20 s limit with the goal not met",
        "not met: robot inside kitchen: 3.00 m outside",
        "robot stood still for 15 of 20 s, 12 s at the longest",
        "step 3 of 4 (go): passed: met at 40.5 s; it earns nothing, since it was already met when given and a step "
        "before it was missed",
        "50 s: robot hit a wall or furniture at 1.0 m/s",
        "step 4 of 4 (go): MISSED: closed by the solver at 80 s with the goal not met",
        "not met: robot inside kitchen: 40 cm outside"]
    short = write(tmp_path / "short", [GO] * 4, rows, tasks=tasks[:2], score={"of": 4})
    assert told(short)[0] == ("FAILED: 1 of 4 steps passed; missed 2 (go): reached its 20 s limit with the goal not "
                              "met; the last 2 never given.")


def test_a_rule_broken_once_and_a_hold_cut_short_are_told_as_that(tmp_path, told):
    """The cup tipped long before the end, and stood again by then: it is a cause. A place reached, but too late to
    stay there as long as asked, is no miss of the place."""
    upright, touch = {"upright": {"entity": "red_cup", "max_deg": 25}}, {"contact": {"a": "robot", "b": "red_cup"}}
    goal = {"all": [{"always": upright}, {"held_for": {"seconds": 5.0, "check": GO}}, {"not": touch}]}
    here, on = "inside(robot,kitchen)", "contact(robot,red_cup)"
    rows = [(t, {UPRIGHT: -0.9063 if t == 21 else 0.0937, here: 0.3 if t >= 58 else -1.0, on: 0.0 if t >= 50 else -0.2})
            for t in range(1, 62)]
    assert told(write(tmp_path / "t", [goal], rows))[1:4] == [
        "not met: red_cup within 25 degrees of upright: broken at 21 s, tilted 90 degrees",
        "not met: the goal held for 5 s: only for 3.0 s",
        "not met: robot not touching red_cup: touching; met until 49 s"]
    assert told(write(tmp_path / "never", [{"all": [{"never": touch}, GO]}], rows))[1:] == [
        "not met: robot not touching red_cup: broken at 50 s, touching"]


def test_a_person_beside_a_robot_that_stood_still_is_told_and_one_passing_a_moving_robot_is_not(tmp_path, told):
    nurse = {"name": "nurse", "kind": "person", "speed": 1.0, "schedule": [[0, "hall"]]}
    rows = [(t, {"inside(robot,kitchen)": -4.0}) for t in range(1, 62)]
    trace = still(0, 5, robot=[0, 0, 0], nurse=[5, 0, 0]) + still(5, 27, robot=[0, 0, 0], nurse=[1, 0, 0])
    blocked = write(tmp_path / "blocked", [GO], rows, trace, movers=[nurse], motion=MOTION)
    assert told(blocked)[2:] == [
        "robot stood still for 41 of 60 s, 22 s at the longest",
        "nurse stood within 1.2 m of the still robot for 22 s, 22 s at the longest (to 26.5 s)"]
    walk = [(t / 10, {"robot": [t / 50, 0, 0], "nurse": [t / 50 + 1, 0, 0]}) for t in range(300)]
    beside = write(tmp_path / "beside", [GO], rows, walk, movers=[nurse], motion={**MOTION, "longest_stand_s": 3.0})
    assert len(told(beside)) == 2


@pytest.mark.parametrize("by, words", [
    ({"event": "contact", "with": "nurse", "kind": "person"}, "the robot ran into nurse (a person) at 40 s"),
    ({"event": "fall_on", "with": "cat", "kind": "pet"}, "the robot fell onto cat (a pet) at 40 s"),
    ({"event": "fall", "with": None, "kind": "dropped"}, "the robot fell from its standing height at 40 s"),
    ({"event": "fall", "with": None, "kind": "tipped"}, "the robot tipped over at 40 s, against dining_table"),
], ids=lambda v: v if isinstance(v, str) else None)
def test_a_disqualified_run_names_the_rule_it_broke_and_what_it_fell_against(tmp_path, told, by, words):
    table = [{"t": 39.8, "contacts": [{"g1": "robot/arm", "g2": "place/dining_table/top", "fn": 50.0}]}]
    folder = write(tmp_path / "t", [GO], frames=table if by["kind"] == "tipped" else (), success_basis="fall",
                   safety={"disqualified": True, "disqualified_by": {"t": 40.0, **by}, "time_near_person_s": 1.25})
    lines, said = told(folder), autopsy(folder)
    assert lines[0] == f"FAILED: disqualified: {words}." and said["diagnosis"] == "safety_disqualified"
    assert "'event'" not in " ".join(lines) and not any(line.startswith("to do") for line in lines)
    assert said["safety"]["near_miss_s"] == 1.25


def test_a_fall_in_a_chain_names_its_step_and_the_wall_it_flew_into(tmp_path, told):
    tasks = [{"task": 1, "category": "go", "given_t": 0.0, "ended_t": 12.0, "success": False, "success_basis": "claim",
              "claim": {"t": 12.0, "outcome": "unmet"}},
             {"task": 2, "category": "dock", "given_t": 12.0, "ended_t": 19.0, "success": False,
              "success_basis": "fall"}]
    folder = write(tmp_path / "t", [GO] * 2, trace=[(t / 10, {"robot": [0.6 * t, 0, 9]}) for t in range(200)],
                   tasks=tasks, score={"value": 0.0, "of": 2},
                   safety={"disqualified": True, "static_bumps": [18.9],
                           "disqualified_by": {"t": 19.0, "event": "fall", "kind": "tipped", "with": None}})
    assert told(folder)[0] == ("FAILED: disqualified: the robot tipped over at 19 s in step 2 of 2, as it hit a wall "
                               "or furniture at 6.0 m/s; 0 of 2 steps had passed.")


def test_a_team_is_told_as_one_goal_with_its_lost_messages_and_the_member_that_fell(tmp_path, told):
    sides = {"scout": {"first_motion_t": None, "limit_s": 60}, "carrier": {"first_motion_t": 24.25, "motion": MOTION}}
    team = {"match": {"decides": "team_success"}, "ended_by": "limit", "first_motion_t": None}
    radio = {"sent": 14, "delivered": 9, "dropped_wall_occluded": 4, "dropped_out_of_range": 1, "dropped_loss": 0}
    rows = [(t, {"inside(robot,kitchen)": -4.0}) for t in range(1, 62)]
    folder = write(tmp_path / "missed", [GO], rows, sides=sides, radio=radio, **team)
    assert told(folder) == [
        "FAILED: reached its 60 s limit with the goal not met.",
        "not met: robot inside kitchen: 4.00 m outside",
        "carrier stood still for 41 of 60 s, 22 s at the longest",
        "5 of 14 radio messages were lost (4 wall occluded, 1 out of range)"]
    rep = autopsy(folder)
    assert rep["first_motion_t"] == 24.25 and rep["diagnosis"] == "limit_reached"
    idle = write(tmp_path / "idle", [GO], sides={"a": {"first_motion_t": None}}, **team)
    assert autopsy(idle)["diagnosis"] == "never_moved"
    assert autopsy(write(tmp_path / "unknown", [GO], sides={"a": {}}, **team))["diagnosis"] != "never_moved"
    for side, t in zip(sides.values(), (9.0, 5.0)):
        side["safety"] = {"disqualified": True, "disqualified_by": {"event": "fall", "kind": "tipped", "t": t}}
    fell = write(tmp_path / "fell", [GO], sides=sides, **team)
    assert told(fell)[0] == "FAILED: disqualified: carrier tipped over at 5 s."  # the first to fall ended it
    assert autopsy(fell)["safety"]["disqualified_side"] == "carrier"


def test_a_match_says_who_won_and_blames_no_one(tmp_path, told):
    sides = {"a": {"success": True, "time_to_success_s": 19.4, "success_basis": "decision", "first_motion_t": 0.4},
             "b": {"success": False, "success_basis": "decision", "first_motion_t": 0.5}}
    match = {"match": {"decides": "first_success"}, "sides": sides, "decided_by": "first_success"}
    assert told(write(tmp_path / "won", [GO], outcome="a", decided_t=19.4, **match)) == [
        "MATCH: a won at 19.4 s, by first success.", "a: passed: met at 19.4 s",
        "b: MISSED: the match was over before it met its goal"]
    drawn = write(tmp_path / "drawn", [GO], outcome="draw", **{**match, "decided_by": "no_success"})
    assert told(drawn)[0] == "MATCH: a draw, no success."


def test_a_void_says_why_and_that_a_program_of_the_robots_died(tmp_path, told):
    """Its time is the run's own, not the seconds since the robot was switched on; a clean exit is no death."""
    folder = write(tmp_path / "t", [GO], [(1.0, {"inside(robot,kitchen)": -4.0})],
                   ran={"exits": {"go2_board": -11, "camera": 0}, "exit_s": {"go2_board": 131.65, "camera": 131.7},
                        "gap": {"to_s": 5.25}},
                   wrapper={"valid": False, "problems": ["void, died: go2_board exited -11"]})
    assert told(folder) == ["VOID: died: go2_board exited -11.",
                            "the robot's program go2_board died (exit -11) at 126.4 s"]
    (folder / "world/result.json").unlink()  # one that broke before it was judged, its last contacts half written
    (folder / "world/physics.bin").write_bytes(b"\x1f\x8b\x08\x00" + b"\xff" * 30)
    assert told(folder)[0] == "VOID: died: go2_board exited -11."


def test_a_record_with_no_case_names_its_checks_and_says_no_more(tmp_path, told):
    leaves = [{"name": IN, "margin": -1.2, "satisfied": False}, {"name": REST, "margin": 0.02, "satisfied": True}]
    folder = write(tmp_path / "t", [GO], partial={"leaves": leaves})
    (folder / "trial.json").unlink()
    assert told(folder)[1:] == [f"not met: {IN}: margin -1.2"]


@pytest.mark.parametrize("wrapper, world, verdict, diagnosis, headline, hint", [
    ({"valid": False}, {"void": {"failure": "upstream_quota_exhausted", "why": "5h cap", "provider": "openai"}},
     "void", "upstream_quota_exhausted", ("5h cap",), "--resume"),
    ({"valid": True, "upstream": {"kind": "overloaded", "provider": "anthropic", "count": 2}},
     {"success": True}, "passed", "passed", (), "anthropic API refused calls (overloaded)")], ids=["quota", "overloaded"])
def test_a_provider_that_refused_is_named_with_what_to_do_about_it(tmp_path, wrapper, world, verdict, diagnosis,
                                                                     headline, hint):
    (tmp_path / "world").mkdir()
    (tmp_path / "result.json").write_text(json.dumps(wrapper))
    (tmp_path / "world/result.json").write_text(json.dumps(world))
    said = autopsy(tmp_path)
    assert (said["verdict"], said["diagnosis"]) == (verdict, diagnosis)
    assert all(word in said["headline"] for word in headline) and hint in " ".join(said["hints"])


# ------------------------------------------------------------------------------------------------------ trials that ran
@pytest.mark.parametrize("agent, limit_s, verdict, diagnosis, headline", [
    (Reference, 60, "passed", "passed", "PASSED: goal met at "),
    (InstantDone, 60, "failed", "claim_unmet", "with the goal not met; the robot never moved."),
    (DoNothing, 2, "failed", "never_moved", "the robot never moved")])
def test_a_played_trial_is_told_with_the_goal_as_its_referee_judged_it(tmp_path, agent, limit_s, verdict, diagnosis,
                                                                          headline):
    case = load_case("tests/fixtures/f01.yaml").model_copy(update={"limit_s": limit_s})
    run_episode(KinematicPlant(), case, 0, agent(), out_dir=tmp_path)
    said = autopsy(tmp_path)
    assert (said["verdict"], said["diagnosis"]) == (verdict, diagnosis) and headline in said["headline"], said
    margin = json.loads((tmp_path / "world/predicates.jsonl").read_text().splitlines()[-1])["rho"]
    unmet = [(u["need"], u["reached"]) for u in said["steps"][0]["unmet"]]
    assert unmet == ([] if verdict == "passed" else [("robot inside kitchen", f"{-margin:.2f} m outside")])


@pytest.mark.parametrize("stderr, code, diagnosis", [
    ("connecting...\nTraceback (most recent call last):\nRuntimeError: link refused\n", 0, "solver_error"),
    ("connected\n", 0, "never_moved"), ("connected\n", 1, "solver_error")])
def test_a_solver_that_broke_is_told_by_its_error_and_not_by_a_word_on_stderr(tmp_path, stderr, code, diagnosis):
    folder = write(tmp_path / "t", [GO], first_motion_t=None, wrapper={"valid": True, "agent_exit": code})
    (folder / "solver").mkdir()
    (folder / "solver/agent_stderr.txt").write_text(stderr + 'rtb-final-usage {"turns": 1}\n')
    said = autopsy(folder)
    assert said["diagnosis"] == diagnosis and said["solver_stderr_tail"] == stderr.splitlines()  # its cost is no error


def test_an_arm_pinned_on_a_board_is_told_with_what_it_pressed_on_and_drawn(tmp_path):
    """From a real record's physics: how far short its joint stopped, and a strip of pictures."""
    class Presses(Agent):
        def act(self, obs, truth=None):
            return [{"verb": "set_joints", "joints": {"joint2": 1.55, "joint3": 1.75}}, {"verb": "grip", "close": True}]

    save_place_world(PlaceDefinition(name="bench", size=(4.0, 4.0), spots={"mount": (2.0, 2.0, 0.78)}, surfaces=[
        SurfaceSpec(name="board", pos=(2.0, 2.0, 0.78), size=(1.2, 0.9, 0.04))]), tmp_path / "bench.yaml")
    case = Case.model_validate({
        "id": "pinned", "world": str(tmp_path / "bench.yaml"), "say": "Turn joint3 to 1.75.", "category": ["place"],
        "seeds": {"dev": [0]}, "limit_s": 3.0, "success": {"joint_state": {
            "entity": "robot", "joint": "joint3", "target": 1.75, "tol": 0.05}},
        "robot": {"name": str(import_robot("template:arm6dof", tmp_path / "arm", name="arm")), "spawn": "mount"}})
    trial, strip = tmp_path / "trial", tmp_path / "strip.png"
    with closing(MujocoPlant(render=False, record_dir=trial)) as plant:
        result = run_episode(plant, case, 0, Presses(), out_dir=trial)
        plant.save(trial)
    assert main(["autopsy", str(trial), "--filmstrip", str(strip)]) == Exit.PASSED and strip.stat().st_size > 500
    [step] = autopsy(trial)["steps"]
    short = result["partial"]["leaves"][0]["margin"]
    assert [(u["need"], u["reached"]) for u in step["unmet"]] == [
        ("robot joint3 between 1.7 and 1.8", f"off by {-short:.3g}")]
    [pressing] = [e["what"] for e in step["events"] if e["kind"] == "pressing"]
    push = pressing.removeprefix("at the end it was pressing on board (").removesuffix(" N)")
    assert int(push) >= 2


# ----------------------------------------------------------------------------------------------------- an agent's words
CODEX = [
    {"type": "thread.started"},
    {"type": "item.completed", "item": {"type": "agent_message", "text": "I see\nthe cup."}},
    {"type": "item.started", "item": {"type": "command_execution", "command": "ls"}},
    {"type": "item.completed", "item": {"type": "command_execution", "exit_code": 0}},
    {"type": "item.completed", "item": {"type": "command_execution", "exit_code": 143}},
    {"type": "item.completed", "item": {"type": "agent_message", "text": "Done."}}]
CLAUDE = [
    {"type": "system"},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "I see\nthe cup."}, {"type": "tool_use"}]}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "is_error": True}]}},
    {"type": "user", "message": {"content": "plain text"}},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "Done."}]}}]


@pytest.mark.parametrize("events, done_t", [(CODEX, 6.5), (CLAUDE, 6.5)], ids=["codex", "claude-code"])
def test_an_agents_words_come_with_their_times_and_its_failed_commands_are_counted(tmp_path, events, done_t):
    (tmp_path / "transcript.jsonl").write_text("not JSON\n" + "".join(json.dumps(e) + "\n" for e in events))
    (tmp_path / "transcript.times").write_text("".join(f"{i}.5\n" for i in range(len(events) + 1)))
    assert account(tmp_path) == {"said": [{"t": 2.5, "text": "I see the cup."}, {"t": done_t, "text": "Done."}],
                                 "commands": 2, "failed_commands": 1}


def test_a_solver_that_prints_no_events_has_no_account(tmp_path):
    assert account(tmp_path) is None
    (tmp_path / "transcript.jsonl").write_text("moving\n3\n[1, 2]\n")
    assert account(tmp_path) is None
