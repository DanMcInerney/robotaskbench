"""Versus in MuJoCo: two X500s racing in one world (tests/fixtures/v02.yaml), a rise and a hold over a door. A sealed
match's links are tests/test_versus_seal.py's, and two robots on the real-time host tests/test_versus_realtime.py's."""

import json
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from rtb.core.agents import DoNothing, Reference
from rtb.core.case import SIDES, Case, load_case
from rtb.core.pairs import case_for
from rtb.core.references.route import RouteReference
from rtb.core.runner import run_episode, run_match, run_roster
from rtb.core.world import REPO, WorldMap
from rtb.engines import plant_factory
from rtb.hosts.realtime.kit import Clock
from rtb.record import watch
from rtb.testing.replay import differences, first_trace_difference, replay

RACE = load_case(Path(__file__).resolve().parent / "fixtures" / "v02.yaml").model_copy(update={"limit_s": 8.0})
SEED = 0


@pytest.fixture(scope="module")
def raced(tmp_path_factory):
    """The reference on side a against idle on side b: its record and its run folder."""
    run = tmp_path_factory.mktemp("raced") / "run"
    with closing(plant_factory(RACE)()) as plant:
        return run_match(plant, RACE, SEED, Reference(), DoNothing(), out_dir=run), run


def test_the_reference_beats_idle_and_each_side_flies_in_its_own_lane_by_its_own_commands(raced):
    """Each drone is set off the spawn spot by its `offset`: b stands there, and a holds over the door moved by its
    own."""
    r, run = raced
    assert r["outcome"] == "a" and r["ended_by"] == "decision", r["outcome"]
    rows = [json.loads(line) for line in (run / "world" / "commands.jsonl").read_text().splitlines()]
    assert {row["robot"] for row in rows} == {"a"} and r["sides"]["a"]["commands_sent"] == len(rows) > 0
    assert r["sides"]["b"]["commands_sent"] == 0
    trace = [json.loads(line)["pos"] for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    spots = WorldMap.load(RACE.world).spots
    for robot in RACE.robots:
        lane = spots[robot.spawn][:2] + robot.offset
        assert trace[0][robot.entity][:2] == pytest.approx(lane, abs=0.05)
        assert trace[-1][robot.entity][0] == pytest.approx(lane[0], abs=0.4)  # the lanes are 0.9 m apart
    assert trace[-1]["b"][:2] == pytest.approx(trace[0]["b"][:2], abs=0.02)


def test_the_match_replays_to_the_bit_side_by_side(raced):
    _, run = raced
    got, trace, expected = replay(run)
    assert differences(got, expected) == []
    recorded = [json.loads(line) for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    assert first_trace_difference(trace, recorded) is None and set(SIDES) <= set(recorded[-1]["pos"])


@pytest.mark.parametrize("named", [False, True])
def test_a_scripted_drone_flies_its_route_beside_an_idle_solver(tmp_path, named):
    """It has no link and no player, even listed first, and its flight is in the trace and in what is watched."""
    entity = "lead" if named else "robot"
    escort = {"spawn": "s_bakery", "yaw": -1.5708, "role": "scripted", "options": {"camera": False},
              "script": {"kind": "route", "goal": "bakery_door", "z": 1.4}}
    idle = {"spawn": "s_cross", "options": {"camera": False}}
    if named:
        robots = {"roster": [{"id": "escort", "robot": "holybro_x500", **escort},
                             {"id": entity, "robot": "holybro_x500", **idle}]}
    else:
        robots = {"robots": [{"entity": "escort", "name": "holybro_x500", **escort}, {"name": "holybro_x500", **idle}]}
    case = Case.model_validate({"id": "scripted-flight", "engine": "mujoco", "world": "street",
                                "say": "Go to the cafe.", "category": ["go"], "seeds": {"dev": [0]},
                                "success": {"inside": {"entity": entity, "region": "cafe_door"}}, "limit_s": 3,
                                **robots})
    run = tmp_path / "run"
    with closing(plant_factory(case)()) as plant:
        if named:
            result = run_roster(plant, case, SEED, {entity: DoNothing()}, out_dir=run)["sides"][entity]
        else:
            plant.build(case.model_copy(update={"robots": [case.robot]}), SEED)  # the scene cached without the escort
            result = run_episode(plant, case, SEED, DoNothing(), out_dir=run)
    assert not result["success"] and result["commands_sent"] == 0
    trace = [json.loads(line)["pos"] for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    assert max(p[entity][2] for p in trace) < 0.3 and max(p["escort"][2] for p in trace) > 1.0
    trial = json.loads((run / "trial.json").read_text())
    assert set(trial["robots"]) == {entity, "escort"} and set(trial["players"]) == {entity}
    data = watch.build(run)
    lead, other = data["sides"]
    assert (lead["entity"], other["entity"]) == (entity, "escort") and lead["colour"] != other["colour"]
    assert other["scripted"] and other["goals"] == [] and other["score"] is None
    assert max(p[2] for p in data["frames"]["robots"]["escort"]) > 1.0
    with closing(plant_factory(case)()) as plant, pytest.raises(ValueError, match="scripted robot escort"):
        plant.add_link("escort", object())
        plant.build(case, SEED)


@pytest.mark.parametrize("reverse", [False, True])
def test_robots_of_two_control_rates_share_one_world_each_at_its_own(monkeypatch, reverse):
    """An X500's flight controller at 500 Hz beside a LeKiwi's servos at 200 Hz, whichever is listed first."""
    robots = [{"id": "scout", "robot": "holybro_x500", "spawn": "hall", "options": {"camera": False}},
              {"id": "carrier", "robot": "lekiwi", "spawn": "dining", "options": {"camera": False}}]
    case = Case.model_validate({
        "id": "mixed-clocks", "world": "house", "engine": "mujoco", "say": "Meet in the kitchen.",
        "category": ["go"], "seeds": {"dev": [0]}, "limit_s": 3,
        "success": {"inside": {"entity": "scout", "region": "kitchen"}},
        "roster": robots[::-1] if reverse else robots})
    with closing(plant_factory(case)()) as plant:
        plant.build(case, SEED)
        peer, board = plant.body("scout"), plant.body("carrier")
        advance, servo, flight = Mock(), Mock(), Mock()
        with monkeypatch.context() as patch:
            patch.setattr(board, "host", Mock(t0=0, advance=advance))
            patch.setattr(board, "clock", Clock(0, episode=True))
            patch.setattr(board, "step", servo)
            patch.setattr(peer, "control", flight)
            plant.step(.05)
        assert flight.call_count == 25 and advance.call_count == 50
        assert [call.args[0] for call in servo.call_args_list] == pytest.approx([n / 200 for n in range(10)])


def test_one_plant_runs_two_recorded_episodes_one_after_the_other(tmp_path):
    case = case_for(REPO / "cases" / "h1-go.yaml", "holybro_x500").model_copy(update={"limit_s": 1.0})
    with closing(plant_factory(case)()) as plant:
        for out in (tmp_path / "first", tmp_path / "second"):
            r = run_episode(plant, case, 0, RouteReference(), out_dir=out, stop_on_success=False)
            assert r["sim_time_s"] == pytest.approx(1.0) and (out / "world" / "poses.jsonl").exists(), out


def test_a_plant_closes_side_bs_drone_when_side_as_close_fails(monkeypatch):
    closed = []
    with pytest.raises(RuntimeError, match="a's drone"), closing(plant_factory(RACE)()) as plant:
        plant.reset(RACE, SEED)
        monkeypatch.setattr(plant.body("a"), "close", Mock(side_effect=RuntimeError("a's drone")))
        monkeypatch.setattr(plant.body("b"), "close", lambda: closed.append("b"))
    assert closed == ["b"]
