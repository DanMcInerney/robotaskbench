"""The `standard` suite: that each mission can be played, that doing what it asks succeeds, and that a guess, or a robot
that is merely there, does not."""

import math
from contextlib import closing, contextmanager
from pathlib import Path

import mujoco
import numpy as np
import pytest
from score_checks import check_pass_score

from rtb.bench.bench import load as load_bench, plan
from rtb.bench.check import check as check_bench
from rtb.bench.suites import audit_suite, list_suites, prefetch_suite, resolve_suite_bench, suite_info
from rtb.core.agents import Agent
from rtb.core.case import load_case
from rtb.core.episode import Episode
from rtb.core.references.custom import PythonReference
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.mujoco.plant import MujocoPlant
from rtb.share import export_bundle

CASES = Path("suites/standard/cases")


def test_every_mission_plays_on_every_seed_differs_between_them_and_can_be_scored_in_part():
    trials = check_bench(resolve_suite_bench("standard")).trials
    assert len(trials) == 80 and not [t.id for t in trials if t.na]
    for task in suite_info("standard")["tasks"]:
        case = load_case(CASES.parent / task["file"])
        assert len(case.milestones) + sum(len(leg.milestones) for leg in case.tasks or []) >= 4, task["id"]
        assert task["domain"] != "legged" or case.realism.falls_fail is True, f"{task['id']}: a fall is no failure"
        still = [o.name for o in case.objects if not isinstance(o.at, list) and not any(o.jitter or ())]
        assert not still, f"{task['id']}: {still} start in one place on every seed"


def test_every_mission_can_be_begun_by_its_robot_and_a_prefetch_gets_the_models_that_no_world_image_holds():
    audit = audit_suite("standard", check_cameras=True)
    assert audit["all_passed"] is True, [r for r in audit["results"] if not r["ok"]]
    assert audit["passed"] == suite_info("standard")["total_tasks"] == 40
    assert set(prefetch_suite("standard")["menagerie_models"]) == {"aloha", "hello_robot_stretch_3", "unitree_g1", "unitree_go2"}


def test_the_suites_are_found_by_name_and_one_is_carried_whole_to_another_machine(tmp_path):
    names = {suite["name"] for suite in list_suites()}
    assert {"standard", "standard-mini", "standard-dynamic", "dexterity", "dynamic_grasp"} <= names
    assert suite_info() == suite_info("standard")
    bench, bundle = resolve_suite_bench("standard-mini"), tmp_path / "standard_mini.rtb"
    files = export_bundle(bench, bundle)["files"]
    assert files[-1] == "standard-mini.yaml" and all(f.startswith("cases/") for f in files[:-1])
    assert len(plan(load_bench(bundle))) == len(plan(load_bench(bench)))


@contextmanager
def played(case):
    """The case's plant and its episode, in this process, ten steps a second."""
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant, \
            closing(Episode(plant, load_case(case), seed=0, clock="fast", control_dt=0.1)) as episode:
        yield plant, episode


def _closed(episode, *report) -> dict:
    """The result once the solver has said what it found, if anything, and closed."""
    for answer in report:
        episode.solver.report(answer)
    episode.tick()
    episode.solver.close()
    for _ in range(30):
        if episode.running:
            episode.tick()
    return episode.result("test")


@pytest.mark.parametrize("looks, right", [(False, True), (True, False), (True, True)])
def test_only_the_right_answer_of_a_robot_that_saw_the_dog_succeeds(looks, right):
    with played(CASES / "task-31-house-inspect-qa.yaml") as (plant, ep):
        ep.tick()
        pup, house = plant.truth().pos["pup"], WorldMap.load("house")
        rooms = {"bedroom": "bedroom", "study": "study", "dining": "dining room", "kitchen": "kitchen"}
        where = next(room for room in rooms if house.regions[room].contains(pup))
        answer = rooms[where] if right else next(said for room, said in rooms.items() if room != where)
        if looks:  # from 1.1 m before the dog, for a full second
            at = int(plant.model.jnt_qposadr[int(plant.model.body_jntadr[plant.adapters["robot"].view.root])])
            plant.data.qpos[at:at + 7] = [pup[0] - 1.1, pup[1], plant.data.qpos[at + 2], 1, 0, 0, 0]
            plant.data.qvel[:] = 0.0
            mujoco.mj_forward(plant.model, plant.data)
            for _ in range(12):
                ep.tick()
        result = _closed(ep, answer)
        assert result["success"] is (looks and right)
        if looks and right:
            check_pass_score(result)


def test_a_car_can_be_parked_through_the_slalom():
    """Mission 14's, on a custom rover."""
    way = [(8.5, 14.8), (12.2, 14.8), (13.1, 16.5), (13.1, 18.6), (13.1, 20.0)]
    with played("tests/fixtures/robots/custom_rover/parking.yaml") as (plant, ep):
        for _ in range(450):
            x, y, _, yaw = plant.observe("robot")["pose"]
            if math.dist((x, y), way[0]) < 0.65 and len(way) > 1:
                way.pop(0)
            last = len(way) == 1
            if last and math.dist((x, y), way[0]) < 0.42 and abs(math.remainder(yaw - math.pi / 2, math.tau)) < 0.30:
                break
            plant.command({"verb": "move_to_point", "x": way[0][0], "y": way[0][1],
                           "yaw": math.pi / 2 if last else None}, robot="robot")
            ep.run_scripted()
            ep.tick()
        plant.command({"verb": "stop"}, robot="robot")
        for _ in range(10):
            ep.tick()
        check_pass_score(_closed(ep))


def test_the_car_flees_and_a_drone_that_follows_it_succeeds():
    """The case's own reference: a pilot who sees all, and turns and climbs as a drone can."""
    case = load_case(CASES / "task-28-city-evasive-pursuit.yaml")
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant, closing(Episode(plant, case, seed=0)) as ep:
        car = next(b for b in range(plant.model.nbody) if "suspect_car" in plant.model.body(b).name)
        pilot, fastest = PythonReference(), 0.0
        pilot.reset(case, ep.world, None)
        while ep.running and ep.t < 90.0:
            t, was = ep.t, plant.data.xpos[car][:2].copy()
            for command in pilot.act(None, plant.truth()):
                plant.command(command, "robot")
            ep.run_scripted()
            ep.tick()
            fastest = max(fastest, float(np.linalg.norm(plant.data.xpos[car][:2] - was)) / max(ep.t - t, 1e-6))
        assert fastest > 4.8, "m/s: it never fled"
        check_pass_score(result := ep.result("test"))
        assert all(m["achieved"] for m in result["partial"]["milestones"])


class _Bystander(Agent):
    """Flies, but never after the car. `hop` crosses the street, lands on its far side looking elsewhere as the car
    drives past, and closes. `hover` holds 6 m over its start, where the car comes by in full view."""

    closes = True
    WEST = 3.1416

    def __init__(self, how):
        self.how, self.name = how, how

    def reset(self, case, world, obs):
        self.aim = np.array([*world.spot("square_w")[:2], 0.3])
        self.yaw = self.WEST
        self.way = {"hover": [(50.0, 70.0, 6.0, self.WEST)],
                    "hop": [(46.0, 66.0, 1.5, self.WEST), (31.5, 66.0, 1.5, self.WEST)]}[self.how]
        self.down = None

    def act(self, obs, truth=None):
        if self.how == "hop" and obs["t"] < 5.0:
            return []
        if not self.way:
            self.down = obs["t"] if self.down is None else self.down
            self.done = obs["t"] > self.down + 8.0
            return [{"verb": "land"}]
        *to, yaw = self.way[0]
        d = np.array(to) - self.aim
        self.aim += d * min(1.0, 0.1 / max(float(np.linalg.norm(d)), 1e-6))
        self.yaw += float(np.clip(yaw - self.yaw, -0.05, 0.05))
        if self.how == "hop" and np.allclose(self.aim, to):
            self.way = self.way[1:]
        x, y, z = map(float, self.aim)
        return [{"verb": "move_to_point", "x": x, "y": y, "z": z, "yaw": self.yaw}]


@pytest.mark.parametrize("how, seed", [("hop", 0), ("hover", 1)])  # seeds on which the car comes by
def test_a_drone_that_never_follows_the_car_earns_little(how, seed):
    """The car drives about by itself, so being near it is not tracking it. Taking off, reaching the street and seeing
    the car are the most such a flight can earn."""
    case = load_case(CASES / "task-28-city-evasive-pursuit.yaml").model_copy(update={"limit_s": 60.0})
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        res = run_episode(plant, case, seed, _Bystander(how))
    credit = {m["name"]: m["credit"] for m in res["partial"]["milestones"]}
    assert not res["safety"]["falls"] and credit["airborne_clearance"] == 1.0  # it flew, and was not cut short
    came_by = min(g for name, g in res["safety"]["min_gap_m"].items() if name == "suspect_car")
    assert came_by < 22.0  # the car did come within the band: only the drone's own part is missing
    assert not res["success"] and res["score"]["value"] < 0.35
    assert all(credit[name] < 0.05 for name in credit if name.startswith(("close_pursuit", "sustain_track")))


def test_an_arm_throws_the_switch_and_presses_the_button_and_is_credited_only_for_what_it_did():
    """Mission 4 on the B601. The button is pressed with the tray empty, so there was nothing to check."""
    from rtb.robots.b601 import arm as b601
    from rtb.robots.b601.body import JOINTS

    with closing(MujocoPlant(render=False, direct_dev=True)) as plant, \
            closing(Episode(plant, load_case(CASES / "task-04-workshop-qa-precision.yaml"), seed=0)) as ep:
        m, d, kit = plant.model, plant.data, plant.adapters["robot"]
        switch, button = (m.jnt_qposadr[next(j for j in range(m.njnt) if name in m.joint(j).name)]
                          for name in ("power_switch", "qa_button"))
        for _ in range(30):
            ep.tick()
        assert d.qpos[button] < 0.005, "it sags under its own weight"
        arm = b601.Arm(kit.view.pos(), kit.view.yaw())
        at_switch, at_button = (d.site(f"articulated/{name}/handle").xpos.copy()
                                for name in ("power_switch", "qa_button"))

        def move_to(xyz):
            state = kit.observe()["state"]
            here, local = np.array([math.radians(state[f"{j}.pos"]) for j in JOINTS]), arm.local(xyz)
            joints = arm.solve("grasp", xyz, b601.hand_down(math.atan2(local[1], local[0])), here)
            if joints is not None:
                goals = np.degrees(arm.holding(joints))
                plant.command({"verb": "send_action", "gripper.pos": 0.0,
                               **{f"{j}.pos": float(goal) for j, goal in zip(JOINTS, goals)}}, "robot")

        for step in range(250):
            if step < 85:  # over the lever, and down beside it
                move_to(at_switch + (-0.05, 0.0, 0.06 if step < 40 else -0.005))
            elif step < 145:  # through it, slowly: one long jump can skim over the handle
                move_to(at_switch + (-0.05 + 0.12 * (step - 84) / 60, 0.0, -0.005))
            else:
                move_to(at_button + (0.0, 0.0, 0.08 if step < 195 else -0.025))
            ep.tick()
        assert d.qpos[switch] >= 0.35 and d.qpos[button] >= 0.012
        result = ep.result("test")
        achieved = {x["name"]: x["achieved"] for x in result["partial"]["milestones"]}
        assert (achieved["toggle_power_switch"], achieved["press_qa_button"]) == (True, False)
        # the switch's credit, and the press's for the two of its three parts that hold
        assert result["score"]["value"] == pytest.approx(0.9 * (0.25 + 0.25 * 2 / 3))
