"""Tests for Phase 3.1: unified N-robot Roster, topologies (`per_robot`/`per_team`/`fleet`),
heterogeneous `Case` rosters, `run_roster()` N-entity execution, and dynamic Rung 4 admission."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rtb.core.agents import Agent
from rtb.core.case import Case
from rtb.core.roster import Roster, RosterEntry
from rtb.core.runner import run_roster
from rtb.fake.plant import KinematicPlant
from rtb.trial.trial import BOXED_REALTIME, refusal, rung4_admitted_kits


class _GoSpot(Agent):
    def __init__(self, name: str, target_xy: tuple[float, float]):
        self.name = name
        self.target = target_xy
        self._sent = False

    def reset(self, case, world, obs) -> None:
        self._sent = False

    def act(self, obs, state=None):
        if not self._sent:
            self._sent = True
            return [{"verb": "move_to_point", "x": self.target[0], "y": self.target[1]}]
        return []


class _Idle(Agent):
    def __init__(self, name: str = "idle"):
        self.name = name

    def act(self, obs, state=None):
        return []


def test_roster_topologies_and_fleet_container_budget():
    # 10 Crazyflies in fleet topology => 1 world + 1 solver box = 2 containers total!
    entries = [
        RosterEntry(id=f"cf_{i}", robot="crazyflie", team="alpha" if i < 5 else "beta", spawn="hall")
        for i in range(10)
    ]
    fleet = Roster(entries=entries, topology="fleet")
    assert fleet.solver_groups() == {"fleet": [f"cf_{i}" for i in range(10)]}
    budget = fleet.container_budget()
    assert budget == {"world": 1, "solver_boxes": 1, "robot_containers": 0, "total": 2}
    assert not fleet.is_heterogeneous

    per_team = Roster(entries=entries, topology="per_team")
    assert set(per_team.solver_groups()) == {"alpha", "beta"}
    assert len(per_team.solver_groups()["alpha"]) == 5
    assert per_team.container_budget()["total"] == 3

    per_robot = Roster(entries=entries, topology="per_robot")
    assert len(per_robot.solver_groups()) == 10
    assert per_robot.container_budget()["total"] == 11


def test_roster_validation_rules():
    with pytest.raises(ValueError, match="unique"):
        Roster(entries=[
            RosterEntry(id="a", robot="turtlebot3", spawn="hall"),
            RosterEntry(id="a", robot="turtlebot3", spawn="kitchen"),
        ])

    with pytest.raises(ValueError, match="requires `script`"):
        RosterEntry(id="s1", robot="turtlebot3", role="scripted", spawn="hall")

    with pytest.raises(ValueError, match="takes no `script`"):
        RosterEntry(id="s1", robot="turtlebot3", role="solver", spawn="hall", script={"waypoints": ["hall"]})


def test_heterogeneous_roster_case_and_sides():
    raw = {
        "id": "p3-hetero-demo",
        "engine": "mujoco",
        "world": "house",
        "say": "Coordinate scouts, carrier, and arm.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 30.0,
        "topology": "per_team",
        "roster": [
            {
                "id": "scout_1",
                "robot": "crazyflie",
                "team": "blue",
                "spawn": "hall",
                "success": {"near": {"entity": "scout_1", "target": "kitchen", "within_m": 0.6}},
            },
            {
                "id": "scout_2",
                "robot": "crazyflie",
                "team": "blue",
                "spawn": "living",
                "success": {"near": {"entity": "scout_2", "target": "study", "within_m": 0.6}},
            },
            {
                "id": "carrier",
                "robot": "lekiwi",
                "team": "blue",
                "spawn": "dining",
                "success": {"near": {"entity": "carrier", "target": "kitchen", "within_m": 0.6}},
            },
            {
                "id": "sorter",
                "robot": "so101",
                "team": "blue",
                "spawn": "dining_arm",
                "success": {"near": {"entity": "sorter", "target": "dining", "within_m": 2.0}},
            },
        ],
    }
    case = Case.model_validate(raw)
    assert case.is_multi_robot
    assert case.solver_entities == ("scout_1", "scout_2", "carrier", "sorter")

    roster = case.to_roster()
    assert roster.is_heterogeneous
    assert roster.kits == {
        "scout_1": "crazyflie",
        "scout_2": "crazyflie",
        "carrier": "lekiwi",
        "sorter": "so101",
    }
    assert roster.solver_groups() == {"blue": ["scout_1", "scout_2", "carrier", "sorter"]}

    views = case.sides()
    assert [v.side for v in views] == ["scout_1", "scout_2", "carrier", "sorter"]
    assert [v.robot.name for v in views] == ["crazyflie", "crazyflie", "lekiwi", "so101"]
    assert [v.kit for v in views] == [v.robot.name for v in views]
    assert set(case.hands()) == {"scout_1/hand", "scout_2/hand", "carrier/hand", "sorter/hand"}


def _scripted_case():
    return Case.model_validate({
        "id": "delivery", "engine": "fake", "world": "house", "say": "Go to the kitchen.",
        "category": ["go"], "seeds": {"dev": [0]}, "limit_s": 0.5,
        "roster": [{"id": "courier", "robot": "point", "role": "scripted", "spawn": "living",
                    "script": {"goal": "study"}, "team": "visitors"},
                   {"id": "driver", "robot": "point", "spawn": "hall", "team": "residents"}],
        "success": {"inside": {"entity": "driver", "region": "kitchen"}},
    })


def test_named_solver_keeps_its_controller_and_scripted_faults_void_the_run(tmp_path):
    from rtb.record import case_of
    from rtb.trial.step_locked import run_step_locked

    case = _scripted_case()
    assert case.is_multi_robot and case.cooperative and case.solver_entities == ("driver",)
    result = run_step_locked(case, agent=_GoSpot("my-driver", (1.0, 0.0)), out_dir=tmp_path)
    driver = result["sides"]["driver"]
    assert driver["agent"] == "my-driver" and driver["commands_sent"] == 1
    saved = json.loads((tmp_path / "trial.json").read_text())
    assert saved["players"] == {"driver": "my-driver"} and set(saved["robots"]) == {"courier", "driver"}
    assert case_of(tmp_path) == case
    with pytest.raises(ValueError, match="courier"):
        run_step_locked(case, agent={"driver": _Idle(), "courier": _Idle()})

    class BrokenPeer(KinematicPlant):
        def report(self, robot="robot"):
            return {"gate": {"void": {"failure": "testbed", "why": "offline"}}} if robot == "courier" else {}

    result = run_roster(BrokenPeer(), case, seed=0, agents={"driver": _Idle()})
    assert result["void"]["sides"] == ["courier"] and set(result["sides"]) == {"driver"}


def test_roster_rejects_scripted_or_shared_channels_and_closes_half_built_wires(monkeypatch):
    from unittest.mock import Mock

    from rtb.exits import Refused
    from rtb.trial import world

    case = _scripted_case()
    for parse in (world._tasks, world._endpoints, world._wires, world._house):
        with pytest.raises(Refused, match="courier"):
            parse(case, ["courier=wrong"])
    pair = Case.model_validate({
        **case.model_dump(exclude={"robots"}),
        "roster": [{"id": "left", "robot": "lekiwi", "spawn": "hall"},
                   {"id": "right", "robot": "microduck", "spawn": "living"}],
    })
    with pytest.raises(Refused, match="own --tasks"):
        world._tasks(pair, ["left=one/path", "right=one/./path"])
    assert world._endpoints(pair, ["right=tcp://localhost:6002"], house=("left",)) == {"right": "tcp://localhost:6002"}
    first = Mock()
    wire_for = Mock(side_effect=[first, None])
    monkeypatch.setattr("rtb.kits.wire.wire_for", wire_for)
    with pytest.raises(Refused, match="microduck"):
        world._wires(pair, ["right=10.0.2.1", "left=10.0.1.1"])
    assert [c.args for c in wire_for.call_args_list] == [("lekiwi", "10.0.1.1"), ("microduck", "10.0.2.1")]
    first.close.assert_called_once()


def test_scripts_and_house_get_real_time_relays_but_a_box_never_does():
    from rtb.kits.wire import relayed

    case = Case.model_validate({
        **_scripted_case().model_dump(exclude={"robots"}),
        "roster": [{"id": "first", "robot": "crazyflie", "spawn": "hall"},
                   {"id": "guide", "robot": "microduck", "spawn": "study", "role": "scripted",
                    "script": {"goal": "living"}},
                   {"id": "driver", "robot": "lekiwi", "spawn": "hall"},
                   {"id": "trainer", "robot": "lekiwi", "spawn": "study"}],
    })
    played = relayed(case, sealed=True, house=("trainer",))
    assert {r.entity for r in played.robots if r.options.get("relay")} == {"guide", "trainer"}
    assert Case.model_validate_json(played.model_dump_json()) == played
    with pytest.raises(ValueError, match="lekiwi"):
        relayed(case.with_options({"relay": True}), sealed=True, house=("trainer",))


def test_roster_rejects_mixed_robot_field():
    with pytest.raises(ValueError, match="not both"):
        Case.model_validate({
            "id": "bad-both",
            "engine": "fake",
            "world": "house",
            "say": "Invalid case.",
            "category": ["go"],
            "seeds": {"dev": [0]},
            "limit_s": 10.0,
            "robot": {"name": "turtlebot3", "spawn": "hall"},
            "roster": [{"id": "a", "robot": "turtlebot3", "spawn": "hall"}],
            "success": {"near": {"target": "kitchen", "within_m": 0.5}},
        })


def test_defaults_unsaid_keeps_lone_case_clean():
    case = Case.model_validate({
        "id": "lone-check",
        "engine": "fake",
        "world": "house",
        "say": "Go to kitchen.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 20.0,
        "robot": {"name": "turtlebot3", "spawn": "hall"},
        "success": {"near": {"target": "kitchen", "within_m": 0.5}},
    })
    dumped = case.model_dump()
    assert "roster" not in dumped
    assert "topology" not in dumped
    assert "arena" not in dumped


def test_run_roster_four_entities_on_fake_plant(tmp_path: Path):
    case = Case.model_validate({
        "id": "p3-four-fake",
        "engine": "fake",
        "world": "house",
        "say": "Four-robot race.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 25.0,
        "topology": "per_robot",
        "roster": [
            {
                "id": "r1",
                "robot": "point",
                "spawn": "hall",
                "success": {"inside": {"entity": "r1", "region": "dining"}},
            },
            {
                "id": "r2",
                "robot": "point",
                "spawn": "living",
                "success": {"inside": {"entity": "r2", "region": "bedroom"}},
            },
            {
                "id": "r3",
                "robot": "point",
                "spawn": "study",
                "success": {"inside": {"entity": "r3", "region": "kitchen"}},
            },
            {
                "id": "r4",
                "robot": "point",
                "spawn": "bedroom",
                "success": {"inside": {"entity": "r4", "region": "hall"}},
            },
        ],
    })
    from rtb.core.world import WorldMap
    w = WorldMap.load("house")
    dining_xy = tuple(w.spot("dining")[:2])

    agents = {
        "r1": _GoSpot("fast_r1", dining_xy),
        "r2": _Idle("idle_r2"),
        "r3": _Idle("idle_r3"),
        "r4": _Idle("idle_r4"),
    }
    out_dir = tmp_path / "run4"
    record = run_roster(KinematicPlant(max_speed=1.5), case, seed=0, agents=agents, out_dir=out_dir)

    assert record["status"] == "ok"
    assert record["outcome"] == "r1"
    assert record["decided_by"] == "first_success"
    assert set(record["sides"]) == {"r1", "r2", "r3", "r4"}
    assert record["sides"]["r1"]["success"] is True
    assert record["sides"]["r2"]["success"] is False
    assert record["match"]["kind"] == "roster"
    assert record["match"]["entities"] == ["r1", "r2", "r3", "r4"]

    # Every entity gets its own predicates-<entity>.jsonl and world/result.json is written.
    assert (out_dir / "world" / "result.json").is_file()
    for ent in ("r1", "r2", "r3", "r4"):
        pfile = out_dir / "world" / f"predicates-{ent}.jsonl"
        assert pfile.is_file()
        rows = [json.loads(line) for line in pfile.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) >= 1


def test_a_team_that_won_is_full_progress_whatever_became_of_a_helpers_own_claim():
    """A team shares one goal, and its success is the goal met: full progress, as one robot's success is. A helper
    that said done at once, with the runner still in the hall, has a failed claim of its own and no progress. Until 15
    December 2026 the team's progress was the mean of its sides', so this team won at half progress."""
    from rtb.core.world import WorldMap
    from rtb.testing.cheaters import InstantDone

    case = Case.model_validate({
        "id": "team-of-two", "engine": "fake", "world": "house", "say": "Get the runner to the dining room.",
        "category": ["go"], "seeds": {"dev": [0]}, "limit_s": 25.0, "topology": "per_robot",
        "success": {"inside": {"entity": "runner", "region": "dining"}},
        "roster": [{"id": "runner", "robot": "point", "spawn": "hall"},
                   {"id": "helper", "robot": "point", "spawn": "living"}]})
    assert case.cooperative
    dining = tuple(WorldMap.load("house").spot("dining")[:2])
    record = run_roster(KinematicPlant(max_speed=1.5), case, seed=0,
                        agents={"runner": _GoSpot("runner", dining), "helper": InstantDone()})
    helper = record["sides"]["helper"]
    assert not helper["success"] and helper["claim"]["outcome"] == "unmet" and helper["score"]["progress"] == 0.0
    assert record["success"] and record["outcome"] == "team" and record["decided_by"] == "team_success"
    assert record["time_to_success_s"] == record["decided_t"]
    expected = round(1 - 0.05 * record["decided_t"] / case.limit_s, 4)
    assert record["score"] == {"value": expected, "progress": 1.0, "safety_factor": 1.0}
    assert record["sides"]["runner"]["score"]["value"] == expected


@pytest.mark.parametrize("arena", [False, True])
def test_named_solvers_replay_the_shared_score_or_arena_win(tmp_path, arena):
    from rtb.core.agents import DoNothing
    from rtb.core.world import WorldMap
    from rtb.testing.replay import differences, replay

    goal = ({"arena": {"template": "race", "checkpoints": ["dining"]}} if arena else
            {"success": {"inside": {"entity": "runner", "region": "dining"}}})
    case = Case.model_validate({
        "id": "named-players", "engine": "fake", "world": "house", "say": "Go to the dining room.",
        "category": ["go"], "seeds": {"dev": [0]}, "limit_s": 25.0, **goal,
        "roster": [{"id": "runner", "robot": "point", "spawn": "hall"},
                   {"id": "helper", "robot": "point", "spawn": "living"}]})
    dining = tuple(WorldMap.load("house").spot("dining")[:2])
    run_roster(KinematicPlant(), case, 0, {"runner": _GoSpot("go", dining), "helper": DoNothing()}, out_dir=tmp_path)
    actual, _, saved = replay(tmp_path)
    assert differences(actual, saved) == []
    if arena:
        assert saved["outcome"] == "runner" and saved["winner_score"] == 0.9765
        assert differences(actual, {**saved, "winner_score": 1.0})
    else:
        assert saved["success"] and saved["score"]["value"] == 0.9705
        old = {**saved, "score": {**saved["score"], "value": 1.0}}
        assert differences(actual, old)
        del old["speed_weight"]
        assert differences(actual, old) == []


def test_rung4_admitted_kits_dynamic_proof_admission(tmp_path: Path):
    # Built-in defaults stay exact
    assert BOXED_REALTIME.issubset(rung4_admitted_kits(tmp_path))

    # Passing ladder_rung4 proof.json dynamically admits a new robot kit
    proof_dir = tmp_path / "my_bot"
    proof_dir.mkdir()
    (proof_dir / "proof.json").write_text(json.dumps({
        "robot": "my_rover",
        "passed": True,
        "gates": {"ladder_rung4": {"passed": True}},
    }), encoding="utf-8")
    assert "my_rover" in rung4_admitted_kits(tmp_path)

    # Failing proof.json is NOT admitted
    bad_dir = tmp_path / "bad_bot"
    bad_dir.mkdir()
    (bad_dir / "proof.json").write_text(json.dumps({
        "robot": "bad_rover",
        "passed": True,
        "gates": {"ladder_rung4": {"passed": False}},
    }), encoding="utf-8")
    assert "bad_rover" not in rung4_admitted_kits(tmp_path)

    # Refusal for an unadmitted realtime kit names BOXED_REALTIME cleanly
    case = Case.model_validate({
        "id": "pupper-vs",
        "engine": "mujoco",
        "world": "house",
        "say": "Pupper versus race.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "robots": [
            {"name": "pupper", "entity": "a", "spawn": "hall"},
            {"name": "pupper", "entity": "b", "spawn": "living"},
        ],
        "match": {
            "kind": "race",
            "decides": "first_success",
            "sides": {
                "a": {"success": {"near": {"entity": "a", "target": "kitchen", "within_m": 0.5}}},
                "b": {"success": {"near": {"entity": "b", "target": "study", "within_m": 0.5}}},
            },
        },
        "limit_s": 30.0,
    })
    msg = refusal(case, proofs_dir=tmp_path)
    assert msg is not None and "BOXED_REALTIME" in msg
