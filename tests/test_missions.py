"""What single missions of the `standard` suite tell the robot and credit it with, on the real engine. The robots are put
where they stand, not driven there."""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml
from test_standard_suite import CASES, played

from rtb.core.case import load_case
from rtb.core.checks import State, compile_check
from rtb.core.checks.trackers import seen
from rtb.core.referee import Referee
from rtb.core.world import WorldMap
from rtb.mujoco.scene_probe import teleport_robot


def mission(number: int) -> Path:
    return next(CASES.glob(f"task-{number:02}-*.yaml"))


def test_a_team_mate_has_the_beacon_in_view_only_while_it_faces_it():
    with played(mission(36)) as (plant, _):
        x, y, z = plant.truth().pos["sar_beacon"]
        for yaw, sees in ((0.0, True), (180.0, False)):
            assert teleport_robot(plant, x - 2.5, y, yaw, z=z + 0.8, entity="hawk")
            assert seen(plant.truth(), "sar_beacon", 12.0, by="hawk") is sees


@pytest.mark.parametrize("number, drone, thing", [(33, "scout", "red_cup"), (36, "hawk", "sar_beacon")])
def test_a_drone_has_found_a_thing_once_it_was_near_with_it_in_view_for_a_second(monkeypatch, number, drone, thing):
    """As the missions say. To fly past it in view, or to be near with it out of view, is not enough."""
    case = load_case(mission(number))
    find = next(m for m in case.milestones if m.check == {"all": case.success["then"][0]["all"]})
    monkeypatch.setattr("rtb.core.checks.trackers.seen", lambda s, *_: s.t >= sees_from)

    def found(near_from: float, near_for: float) -> bool:
        check = compile_check(find.check, WorldMap.load(case.world))
        return any([check(State(t=t, pos={thing: np.zeros(3), drone: np.array(
            [1.0 if near_from <= t < near_from + near_for else 9.0, 0.0, 1.0])}, radius={drone: 0.2, thing: 0.05}))
            for t in (round(0.05 * k, 2) for k in range(120))])

    sees_from = 0.5
    assert found(2.0, 1.2) and found(0.5, 1.2)
    assert not found(2.0, 0.6)
    sees_from = 2.6
    assert not found(2.0, 1.2)


def test_a_rover_already_beside_the_sedan_as_the_drone_first_sees_it_can_still_intercept_it(monkeypatch):
    case = load_case(mission(35))
    intercepts = compile_check(case.success["all"][1], WorldMap.load(case.world))
    monkeypatch.setattr("rtb.core.checks.trackers.seen", lambda s, *_: s.t >= 1.0)

    def at(t: float, apart: float) -> bool:
        return intercepts(State(t=t, pos={"suspect_car": np.zeros(3), "rover": np.array([apart, 0.0, 0.0]),
                                          "eagle": np.array([9.0, 0.0, 5.0])},
                                radius={"rover": 0.4, "eagle": 0.4, "suspect_car": 1.0}))

    assert not any([at(0.1 * k, 5.0) for k in range(40)])  # it was there before the drone saw anything
    assert not any([at(4.0 + 0.1 * k, 20.0) for k in range(10)])
    assert at(5.0, 5.0) and at(5.1, 20.0)


def test_a_robot_above_a_cup_is_not_beside_it():
    with played(mission(7)) as (plant, _):
        x, y, _ = plant.truth().pos["red_cup"]
        assert teleport_robot(plant, x, y, 0.0, z=6.0)
        assert plant.truth().gap("robot", "red_cup") > 4.0


def test_a_team_fails_as_soon_as_one_of_it_falls():
    with played(mission(34)) as (plant, episode):
        at = plant.adapters["loader"].view.qadr
        plant.data.qpos[at + 3:at + 7] = [0.0, 1.0, 0.0, 0.0]  # on its head
        mujoco.mj_forward(plant.model, plant.data)
        episode.tick()
        assert not episode.running
        result = episode.result("a", "b")
    assert result["success"] is False and result["score"]["value"] == 0.0


def test_a_drone_pushed_along_the_floor_has_not_taken_off():
    with played(mission(25)) as (plant, episode):
        for k in range(17):
            if k >= 5:
                plant.data.qpos[plant.adapters["robot"].view.qadr] += 0.0065
                mujoco.mj_forward(plant.model, plant.data)
            episode.tick()
        result = episode.result("test")
    assert not {m["name"]: m["achieved"] for m in result["partial"]["milestones"]}["takeoff_airborne"]
    assert result["score"]["value"] < 0.02


def test_a_drone_confirms_a_beacon_from_where_its_camera_sees_it_and_not_from_above_it():
    """Its camera looks forward. Near the beacon is all of the last milestone that earns, and near alone isn't it done."""
    leg = load_case(mission(30)).legs()[0]
    with played(mission(30)) as (plant, _):
        referee, t = Referee(leg, plant.world, 0), 0.0
        plant.look_for(referee.sighted)

        def milestones(back: float | None = None, up: float = 0.0) -> dict:
            nonlocal t
            if back is not None:
                x, y, _ = plant.truth().pos["sar_beacon"]
                assert teleport_robot(plant, x - back, y, 0.0, z=up)
            for _ in range(3):  # as long as it takes to notice something
                t += 0.5
                truth = plant.truth()
                robot = {**truth.extra["robots"]["robot"], "controlled": True}  # as if a pilot had flown it there
                referee.update(replace(truth, t=t, extra={**truth.extra, "robots": {"robot": robot}}))
            return {m["name"]: m for m in referee.result()["partial"]["milestones"]}

        milestones()  # on the pad, where it starts
        far = milestones(back=8.0, up=3.0)
        assert far["visual_acquire_beacon"]["achieved"] and not far["hover_confirm_beacon"]["achieved"]
        above = milestones(back=0.0, up=3.0)["hover_confirm_beacon"]
        assert not above["achieved"] and above["credit"] == pytest.approx(0.5, abs=0.01)  # it is there, and hasn't seen it
        assert not referee.basis_holding and referee.result()["score"]["progress"] < 1.0
        assert milestones(back=3.0, up=1.6)["hover_confirm_beacon"]["achieved"] and referee.basis_holding


def test_the_sweepers_sentence_leads_to_the_bay_the_depot_paints_on_its_floor():
    """Each length and turn it says is the map's, and what marks the bay is what a camera can find. The robot faces +x on
    its mat, so ahead is east and its left north."""
    case, world = load_case(mission(17)), WorldMap.load("depot")
    place = yaml.safe_load(Path("worlds/depot.yaml").read_text())["place"]
    sweep, office, _ = (leg.say for leg in case.legs())
    bay, mat = world.regions["bay"], world.spot("mat")
    (x0, y0), (x1, y1) = bay.min, bay.max
    strips = np.array([[p["pos"][k] + side * p["size"][k] / 2 for side in (-1, 1) for k in (0, 1)]
                       for p in place["props"] if p.get("material") == "rgb:0.98,0.9,0.31"])
    assert len(strips) == 4 and [*strips[:, :2].min(0), *strips[:, 2:].max(0)] == pytest.approx([x0, y0, x1, y1])
    assert "marked out in yellow" in sweep and "4 m each way" in sweep and x1 - x0 == y1 - y0 == 4.0
    assert "strip 45 cm wide" in sweep and case.legs()[0].success["covered"]["width_m"] == 0.45
    door, office_door = ({o["name"]: o["at"] for o in place["openings"]}[name] for name in ("charging", "office"))
    assert "3 m ahead and a little to your left" in sweep and case.robot.yaw == 0.0
    assert door[0] - mat[0] == pytest.approx(3.0, abs=0.1) and 0.5 < door[1] - mat[1] < 1.5
    assert "turn right, and drive about 12 m" in sweep and door[1] - y1 == pytest.approx(12.0, abs=0.5)
    assert "past the ends of the racks" in sweep and world.regions["storage"].min[1] > y1
    assert "ahead and just to your left" in sweep and 0.0 < x0 - (door[0] + 1.3) < 1.5  # from the middle of the aisle
    assert "about 14 m to the loading dock" in office and office_door[0] - (x0 + x1) / 2 == pytest.approx(14.0, abs=0.5)
    assert "then turn left" in office and world.regions["dock"].min[0] < office_door[0]
    assert "about 10 m ahead" in office and office_door[1] - (y0 + y1) / 2 == pytest.approx(10.0, abs=1.0)
    assert "loading bay" not in sweep + office  # the depot's loading dock is another place
