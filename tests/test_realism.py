"""Realism (a case's `realism`, rtb/core/case.py `Realism`): what a real robot showed that RTB leaves out unless a case
asks, each part off by default, and a case that asks for none the case it always was. Through the public interfaces:
a case's options and its dump, an episode's result, and the plant's truth of where it set each body down.

A fall is the plant's word in its truth (a kit's `fallen`, the body's height against its `set_down_z`): here a fake
plant's point tips or drops at a set time, since what the episode makes of a fall is the same whatever the engine, and
the MuJoCo plant's own words are read off its built bodies.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from rtb.core.bridge import free_endpoint, serve_episode
from rtb.core.bridge_client import BridgeClient
from rtb.core.case import Case, load_case
from rtb.core.checks import State
from rtb.core.pairs import case_for
from rtb.core.referee import counted
from rtb.core.references.route import Leg, RouteReference
from rtb.core.runner import run_episode
from rtb.core.safety import DROP_M
from rtb.fake.plant import KinematicPlant
from rtb.mujoco.plant import MujocoPlant

FIX = Path(__file__).parent / "fixtures"
F01 = FIX / "f01.yaml"  # the point's Go to the kitchen: on seed 0 the route holds at 17.85 s
FALLS_FAIL = {"realism": {"falls_fail": True}}


def asking(case: Case, realism: dict) -> Case:
    """`case` with `realism`, validated as a case file saying so would be."""
    return Case.model_validate({**case.model_dump(), **realism})


def falls_fail(case: Case) -> Case:
    """`case` asking for `falls_fail` on MuJoCo, where a fall can happen; `Falls` stands in for MuJoCo's bodies."""
    return asking(case, {"engine": "mujoco", **FALLS_FAIL})


class Falls(KinematicPlant):
    """The fake plant, whose robot falls at `at` as a MuJoCo body's truth says one did: "tipped" over (its `fallen` fact
    from then on), or lower than where it was set down by `drop_m`, a body on the ground ("dropped") or a flyer, whose
    truth has no level ("flew")."""

    def __init__(self, how: str, at: float, drop_m: float = 0.0):
        super().__init__()
        self.how, self.at, self.drop_m = how, at, drop_m

    def truth(self) -> State:
        s = super().truth()
        fell = s.t >= self.at - 1e-9
        facts = {"fallen": fell and self.how == "tipped"}
        facts |= {"motors_stopped": False} if self.how == "flew" else {"set_down_z": 0.0}
        pos = {**s.pos, "robot": s.pos["robot"] - np.array([0.0, 0.0, self.drop_m if fell else 0.0])}
        return State(t=s.t, pos=pos, radius=s.radius, extra={"robots": {"robot": facts}})


class ClosesOnArrival(RouteReference):
    closes = True

    def act(self, obs, truth=None):
        out = super().act(obs, truth)
        self.done = self.done or self.leg is Leg.DONE  # the route is done: close at once
        return out


def test_realism_is_a_cases_option_and_a_case_that_asks_for_none_is_the_case_it_always_was():
    """A case says nothing and asks for no part, and its dump (what the episode cache and every result keep of it) has
    no word of realism; one that asks keeps it, and so does a robot swapped in. A part there is not is refused, and so
    is one that cannot act: a fall on the fake engine, whose point never falls."""
    case = load_case(FIX / "w01.yaml")
    assert not case.realism.asked and "realism" not in case.model_dump() and "realism" not in case.model_dump_json()
    asked = asking(case, FALLS_FAIL)
    assert asked.realism.asked and asked.model_dump()["realism"] == {"falls_fail": True}
    assert Case.model_validate(asked.model_dump()) == asked
    assert case_for(asked, "lekiwi").realism.falls_fail
    with pytest.raises(ValueError):
        asking(case, {"realism": {"stairs": True}})
    with pytest.raises(ValueError, match="runs on mujoco"):
        asking(load_case(F01), FALLS_FAIL)


def test_under_falls_fail_a_tip_ends_the_run_where_it_fell_disqualified_and_without_it_the_run_goes_on():
    """The point tips over at 8 s on its way to the kitchen. A case that asks for `falls_fail` ends the run there: no
    success, judged on the fall, disqualified by it, nothing done, and the report's rule counts it nothing. A case that
    does not counts the fall against the safety factor and goes on to the kitchen, as it always did: the result is the
    one where it never fell but for its safety record."""
    case = load_case(F01)
    upright = run_episode(KinematicPlant(), case, 0, RouteReference())
    fell = run_episode(Falls("tipped", 8.0), falls_fail(case), 0, RouteReference())
    assert fell["sim_time_s"] == 8.0 and fell["realism"] == {"falls_fail": True}, fell["sim_time_s"]
    assert (fell["success"], fell["success_basis"]) == (False, "fall")
    assert fell["safety"]["disqualified_by"] == {"t": 8.0, "event": "fall", "with": None, "kind": "tipped"}
    assert fell["score"]["parts_done"] == 0 and fell["composite"] == 0.0 and counted(fell, []) == (False, 0.0)
    went_on = run_episode(Falls("tipped", 8.0), case, 0, RouteReference())
    assert "realism" not in went_on and went_on["safety"]["disqualified_by"] is None
    assert went_on["safety"]["falls"] == [8.0] and went_on["composite"] < upright["composite"]
    for key in ("success", "success_basis", "time_to_success_s", "score", "sim_time_s"):
        assert went_on[key] == upright[key], key


def test_a_fall_in_the_window_after_the_agents_close_fails_its_claim_and_the_close_stays_its_own():
    """The agent closes on arrival and the robot tips over in the window after it, at 20 s: under `falls_fail` the run
    ends there, failed on the fall, with the close still the agent's own; without, the claim holds as it would have."""
    case = load_case(F01)
    held = run_episode(Falls("tipped", 20.0), case, 0, ClosesOnArrival())
    assert (held["success"], held["success_basis"]) == (True, "claim"), held["claim"]
    assert held["claim"]["t"] < 20.0 < held["sim_time_s"]
    fell = run_episode(Falls("tipped", 20.0), falls_fail(case), 0, ClosesOnArrival())
    assert (fell["success"], fell["success_basis"], fell["sim_time_s"]) == (False, "fall", 20.0), fell["claim"]
    assert fell["claim"]["t"] == held["claim"]["t"] and not fell["claim"]["verified"]
    assert fell["safety"]["disqualified_by"]["t"] == 20.0


@pytest.mark.xdist_group("realtime")
def test_a_first_close_after_the_robots_fall_is_kept_as_late_and_ends_the_servers_linger(tmp_path):
    """Served, a robot falls in its solver's part and its client closes after that: refused, kept as the late close it
    is, and the server lingers no longer, as after a limit. Before, it was dropped, and the server lingered its
    whole time."""
    endpoint, out = free_endpoint(), {}
    server = threading.Thread(daemon=True, target=lambda: out.update(serve_episode(
        Falls("tipped", 0.5), falls_fail(load_case(F01)), 0, endpoint=endpoint, linger_s=60.0, out_dir=tmp_path)))
    server.start()
    with BridgeClient(endpoint, timeout_ms=10_000) as client:
        while not client.status()["over"]:
            time.sleep(0.02)
        late = client.done()
    server.join(timeout=20)
    assert not late["ok"] and "by the robot's fall" in late["reason"] and not server.is_alive(), late
    saved = json.loads((tmp_path / "world" / "result.json").read_text())
    assert saved["client_closed_t"] is None and saved["client_closed_late_t"] >= 0.5, saved
    assert saved["success_basis"] == "fall" and "stopped_by" not in saved


def test_a_body_on_the_ground_that_drops_a_level_has_fallen_and_a_flyer_that_flies_lower_has_not():
    """Under `falls_fail`: the point more than DROP_M lower at 8 s than where it was set down has dropped a level (a
    step, a stair) and the run ends there; a few centimetres is the floor's; a flyer, whose truth has no level, goes
    lower by flying there."""
    case = falls_fail(load_case(F01))
    dropped = run_episode(Falls("dropped", 8.0, DROP_M + 0.05), case, 0, RouteReference())
    assert dropped["safety"]["disqualified_by"] == {"t": 8.0, "event": "fall", "with": None, "kind": "dropped"}
    assert dropped["success_basis"] == "fall" and dropped["safety"]["falls"] == []
    for how, drop_m in (("dropped", DROP_M - 0.05), ("flew", 0.5)):
        r = run_episode(Falls(how, 8.0, drop_m), case, 0, RouteReference())
        assert r["success"] and r["safety"]["disqualified_by"] is None, (how, r["safety"])


def test_the_mujoco_plant_gives_each_body_on_the_ground_the_level_it_set_it_down_at_and_a_flyer_none():
    """Built and bound, no robot started: LeKiwi's truth holds the level its body was set down at, where it stands;
    the Crazyflie's holds none, a flyer's way down a level being its own."""
    for robot, on_ground in (("lekiwi", True), ("crazyflie", False)):
        plant = MujocoPlant()
        try:
            plant.build(case_for(FIX / "w01.yaml", robot), 0)
            s = plant.truth()
        finally:
            plant.close()
        level = s.robot("robot", "set_down_z")
        assert (level is not None) == on_ground, (robot, s.extra["robots"])
        if on_ground:
            assert level == pytest.approx(float(s.pos["robot"][2]), abs=1e-9)
