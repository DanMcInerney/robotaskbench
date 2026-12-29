"""A case with a `roster`: several robots of any kinds, each with a solver of its own."""

from __future__ import annotations

import json
import math
from contextlib import closing

import pytest

from rtb.core.agents import Agent, DoNothing
from rtb.core.case import Case
from rtb.core.pairs import attempt
from rtb.core.references.station import StationReference
from rtb.core.runner import run_roster
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.kits.wire import relayed
from rtb.mujoco.plant import MujocoPlant
from rtb.record.inputs import case_of
from rtb.testing.cheaters import InstantDone
from rtb.testing.replay import differences, replay
from rtb.trial.live import play
from rtb.trial.step_locked import run_step_locked

DINING = tuple(WorldMap.load("house").spot("dining")[:2])


def _case(*robots: dict, **fields) -> Case:
    """A case in the house with this roster, on the fake plant with point robots unless it says otherwise."""
    return Case.model_validate({
        "id": "team", "engine": "fake", "world": "house", "say": "Go to the dining room.", "category": ["go"],
        "seeds": {"dev": [0]}, "limit_s": 25.0,
        "roster": [{"robot": "point", "spawn": "hall", **robot} for robot in robots], **fields})


def _in(entity: str, region: str) -> dict:
    return {"inside": {"entity": entity, "region": region}}


class _Go(Agent):
    def __init__(self, name: str = "go", to: tuple[float, float] = DINING):
        self.name, self.to = name, to

    def act(self, obs, state=None):
        to, self.to = self.to, None
        return [{"verb": "move_to_point", "x": to[0], "y": to[1]}] if to else []


@pytest.mark.parametrize("robots, fields, why", [
    ([{"id": "a"}, {"id": "a", "spawn": "kitchen"}], {}, "needs an entity of its own"),
    ([{"id": "a"}, {"id": "s1", "role": "scripted"}], {}, "a scripted robot has a `script`"),
    ([{"id": "a", "script": {"goal": "hall"}}], {}, "the solver has none"),
    ([{"id": "s1", "role": "scripted", "script": {"goal": "hall"}}], {}, "at least one robot that a solver drives"),
    ([{"id": "a"}], {"robot": {"name": "point", "spawn": "hall"}}, "not both"),
])
def test_a_roster_of_robots_that_cannot_play_is_refused(robots, fields, why):
    with pytest.raises(ValueError, match=why):
        _case(*robots, success=_in("a", "kitchen"), **fields)


VISIT = (dict(id="courier", role="scripted", spawn="living", script={"goal": "study"}, team="visitors"),
         dict(id="driver", team="residents"))


def test_a_scripted_robot_has_no_player_and_its_fault_voids_the_run(tmp_path):
    case = _case(*VISIT, success=_in("driver", "kitchen"), limit_s=0.5)
    assert case.cooperative and case.solver_entities == ("driver",)
    result = run_step_locked(case, agent=_Go("my-driver", (1.0, 0.0)), out_dir=tmp_path)
    driver = result["sides"]["driver"]
    assert driver["agent"] == "my-driver" and driver["commands_sent"] == 1
    saved = json.loads((tmp_path / "trial.json").read_text())
    assert saved["players"] == {"driver": "my-driver"} and set(saved["robots"]) == {"courier", "driver"}
    assert case_of(tmp_path) == case
    with pytest.raises(ValueError, match="courier"):
        run_step_locked(case, agent={"driver": DoNothing(), "courier": DoNothing()})

    class BrokenPeer(KinematicPlant):
        def report(self, robot="robot"):
            return {"gate": {"void": {"failure": "testbed", "why": "offline"}}} if robot == "courier" else {}

    result = run_roster(BrokenPeer(), case, seed=0, agents={"driver": DoNothing()})
    assert result["void"]["sides"] == ["courier"] and set(result["sides"]) == {"driver"}


@pytest.mark.parametrize("given", [
    {"tasks": {"driver": "a", "courier": "b"}},
    {"tasks": {"driver": "a"}, "house": {"driver": "reference"}},
    {"tasks": {}},
    {"tasks": {}, "house": {"driver": "reference"}, "wires": {"driver": None}},
])
def test_only_a_solver_has_a_channel_and_each_side_has_one_player(given):
    with pytest.raises(ValueError, match="is a solver's, with a task channel, or the house's"):
        play(KinematicPlant(), _case(*VISIT, success=_in("driver", "kitchen")), 0, **given)


def test_scripts_and_house_get_real_time_relays_but_a_box_never_does():
    case = _case(dict(id="first", robot="holybro_x500"), dict(id="driver", robot="lekiwi"),
                 dict(id="guide", robot="microduck", spawn="study", role="scripted", script={"goal": "living"}),
                 dict(id="trainer", robot="lekiwi", spawn="study"), success=_in("driver", "kitchen"))
    played = relayed(case, sealed=True, house=("trainer",))
    assert {r.entity for r in played.robots if r.options.get("relay")} == {"guide", "trainer"}
    assert Case.model_validate_json(played.model_dump_json()) == played
    with pytest.raises(ValueError, match="lekiwi"):
        relayed(case.with_options({"relay": True}), sealed=True, house=("trainer",))


def test_the_first_of_four_robots_with_goals_of_their_own_wins(tmp_path):
    goals = {"r1": ("hall", "dining"), "r2": ("living", "bedroom"), "r3": ("study", "kitchen"),
             "r4": ("bedroom", "hall")}
    case = _case(*(dict(id=i, spawn=at, success=_in(i, goal)) for i, (at, goal) in goals.items()), topology="per_robot")
    record = run_roster(KinematicPlant(max_speed=1.5), case, seed=0, out_dir=tmp_path,
                        agents={"r1": _Go(), **{i: DoNothing() for i in ("r2", "r3", "r4")}})
    assert (record["outcome"], record["decided_by"]) == ("r1", "first_success")
    assert {i: side["success"] for i, side in record["sides"].items()} == {i: i == "r1" for i in goals}
    assert record["match"]["kind"] == "roster" and record["match"]["entities"] == list(goals)
    assert all((tmp_path / "world" / f"predicates-{i}.jsonl").stat().st_size for i in goals)


def test_a_team_that_won_is_full_progress_whatever_became_of_a_helpers_own_claim():
    """A team shares one goal. A helper that said done at once has a failed claim of its own, and no progress."""
    case = _case(dict(id="runner"), dict(id="helper", spawn="living"), success=_in("runner", "dining"),
                 topology="per_robot")
    record = run_roster(KinematicPlant(max_speed=1.5), case, seed=0,
                        agents={"runner": _Go(), "helper": InstantDone()})
    helper = record["sides"]["helper"]
    assert not helper["success"] and helper["claim"]["outcome"] == "unmet" and helper["score"]["progress"] == 0.0
    assert record["success"] and (record["outcome"], record["decided_by"]) == ("team", "team_success")
    assert record["time_to_success_s"] == record["decided_t"]
    expected = round(1 - 0.05 * record["decided_t"] / case.limit_s, 4)
    assert record["score"] == {"value": expected, "progress": 1.0, "safety_factor": 1.0}
    assert record["sides"]["runner"]["score"]["value"] == expected


def test_a_team_that_fell_short_earns_what_a_lone_robot_does_that_got_as_far():
    fields = {"success": _in("runner", "dining"), "topology": "per_robot", "limit_s": 4.0}
    spawned = {"runner": dict(id="runner"), "helper": dict(id="helper", spawn="living")}
    alone, team = (run_roster(KinematicPlant(max_speed=1.5), _case(*map(spawned.get, names), **fields), seed=0,
                              agents={i: _Go() for i in names}) for names in (["runner"], ["runner", "helper"]))
    lone = alone["sides"]["runner"]["score"]
    assert not team["success"] and 0.2 < lone["progress"] < 0.9
    assert (team["score"]["value"], team["score"]["progress"]) == (lone["value"], lone["progress"])


@pytest.mark.parametrize("race", [False, True])
def test_named_solvers_replay_the_shared_score_or_the_races_win(tmp_path, race):
    robots = [dict(id="runner"), dict(id="helper", spawn="living")]
    if race:
        case = _case(*({**r, "success": _in(r["id"], "dining")} for r in robots))
    else:
        case = _case(*robots, success=_in("runner", "dining"))
    run_roster(KinematicPlant(), case, 0, {"runner": _Go(), "helper": DoNothing()}, out_dir=tmp_path)
    actual, _, saved = replay(tmp_path)
    assert differences(actual, saved) == []
    if race:
        assert saved["outcome"] == "runner" and saved["winner_score"] == 0.9765
        assert differences(actual, {**saved, "winner_score": 1.0})
    else:
        assert saved["success"] and saved["score"]["value"] == 0.9705
        assert differences(actual, {**saved, "score": {**saved["score"], "value": 1.0}})


@pytest.mark.parametrize("first, second, wrong", [
    ("so101:dining_arm", "hunter_se:living", None), ("hunter_se:living", "so101:dining_arm", None),
    ("so101:living", "hunter_se:hall", "so101 works at a station"),
    ("hunter_se:hall", "lekiwi:dining_arm", "not lekiwi")])
def test_each_robot_of_a_team_is_asked_about_its_own_place(first, second, wrong):
    """A rover works beside an arm on its bench."""
    robots = [dict(zip(("robot", "spawn"), r.split(":")), id=i) for i, r in (("a", first), ("b", second))]
    case = _case(*robots, engine="mujoco", topology="per_robot", success={"parked": {"entity": "a"}})
    reasons = attempt(case, case.kit, sealed=True)
    assert reasons == [] if wrong is None else len(reasons) == 1 and wrong in reasons[0]


class _OnCue(Agent):
    """Goes `to` once it hears the radio say `cue` (at once, with none), and says `then` when it is `at_z` high."""

    def __init__(self, name: str, to: dict, cue: str | None = None, then: str | None = None, at_z: float = 0.0):
        self.name, self.to, self.cue, self.then, self.at_z = name, to, cue, then, at_z

    def act(self, obs, state=None):
        if self.cue is not None and all(m["payload"] != {"phase": self.cue} for m in obs.get("radio") or ()):
            return []
        self.cue, out = None, []
        if self.to:
            out.append({"verb": "move_to_point", **self.to})
            self.to = None
        if self.then and float(obs["pose"][2]) >= self.at_z:
            out.append({"verb": "radio_send", "to": "*", "payload": {"phase": self.then}})
            self.then = None
        return out


class _SortsOnCue(StationReference):
    """The house's own arm, still until it hears the radio say `handoff`."""

    heard = False

    def act(self, obs, state=None):
        self.heard = self.heard or any(m["payload"] == {"phase": "handoff"} for m in obs.get("radio") or ())
        return super().act(obs, state) if self.heard else []


def test_four_unlike_robots_hand_a_thing_over_in_one_mujoco_world_by_radio(tmp_path):
    """Two drones, a LeKiwi and a bolted SO-101 step in one world, each at its own rate. The second drone starts when
    it hears the first, and the other two when they hear the second, over a radio that walls stop."""
    still = {"options": {"camera": False}, "team": "blue"}
    case = _case(
        dict(id="scout_1", robot="holybro_x500", spawn="living", offset=[0.8, 0.2], **still),
        dict(id="scout_2", robot="holybro_x500", spawn="dining", offset=[-0.8, -0.4], **still),
        dict(id="carrier", robot="lekiwi", spawn="dining", offset=[0.0, 0.2], **still),
        dict(id="sorter", robot="so101", spawn="dining_arm", yaw=math.pi, **still,
             reference={"kind": "station", "place": "red_block", "tray": "dining_arm_tray"}),
        engine="mujoco", radio={"range_m": 15.0, "through_walls": False, "latency_ms": 20.0, "kbps": 250.0},
        objects=[{"name": "red_block", "at": "dining_arm_ahead", "shape": "box", "size": [0.04, 0.04, 0.04],
                  "colour": [0.85, 0.12, 0.10], "mass": 0.05}],
        success={"all": [_in("scout_1", "living"), _in("scout_2", "dining"), _in("carrier", "dining"),
                         _in("red_block", "dining_arm_tray")]})
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        record = run_roster(plant, case, seed=0, out_dir=tmp_path, agents={
            "scout_1": _OnCue("scout_1", {"x": 7.6, "y": 2.9, "z": 0.6}, then="relay", at_z=0.35),
            # above the 0.86 m table, in sight of the arm
            "scout_2": _OnCue("scout_2", {"x": 9.8, "y": 3.0, "z": 1.2}, cue="relay", then="handoff", at_z=1.05),
            "carrier": _OnCue("carrier", {"x": 10.0, "y": 3.2}, cue="handoff"), "sorter": _SortsOnCue()})
        rates = {entity: robot.step_divider for entity, robot in plant.adapters.items()}
    assert rates == {"scout_1": 2, "scout_2": 2, "carrier": 5, "sorter": 5}
    assert record["success"] and record["outcome"] == "team"
    heard = [json.loads(line) for line in (tmp_path / "world" / "radio.jsonl").read_text().splitlines()]
    heard = {(e["from"], e["to"]) for e in heard if e["event"] == "delivered"}
    assert {("scout_1", "scout_2"), ("scout_2", "sorter"), ("scout_2", "carrier")} <= heard
