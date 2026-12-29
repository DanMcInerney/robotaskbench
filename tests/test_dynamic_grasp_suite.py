"""The `dynamic_grasp` suite: arms bolted down take things that move. Its things move as its cases say, and an arm that is
told where everything is can do the work in time."""

import math
from contextlib import closing
from pathlib import Path

import fr3_tasks
import mujoco
import numpy as np
import pytest
from so101_follower import held_so101  # noqa: F401  (a fixture)
from test_dexterity_suite import ALL_JOINTS, _ik, _write

from rtb.bench.suites import audit_suite, resolve_suite_bench, suite_info
from rtb.core.abilities import refusal
from rtb.core.case import load_case
from rtb.core.referee import Referee
from rtb.core.runner import run_episode
from rtb.kits import sts3215
from rtb.mujoco.plant import MujocoPlant

CASES = {path.stem[:5]: path for path in sorted(Path("suites/dynamic_grasp/cases").glob("*.yaml"))}


def test_every_task_of_the_suite_is_found_scores_nothing_for_nothing_and_shows_its_pictures():
    info = suite_info("dynamic_grasp")
    assert info["total_tasks"] == len(CASES) == 5 and set(info["robots"]) == {"so101", "b601", "franka_fr3", "aloha"}
    assert resolve_suite_bench("dynamic_grasp").is_file() and suite_info("dynamic_grasp-3d")["total_tasks"] == 2
    audit = audit_suite("dynamic_grasp", check_cameras=True)
    assert audit["all_passed"] is True and audit["total"] == 5, audit
    for task in audit["results"]:
        assert task["inaction_score"] == 0.0 and task["milestones"] >= 5, task
        assert task["camera_std"] > 5.0 and task["ego_camera_std"] > 5.0, task


@pytest.mark.parametrize("case", CASES)
def test_only_an_arm_bolted_down_may_try_a_task(case):
    case = load_case(CASES[case])
    assert refusal(case, case.robot.name) == []
    for mobile in ("lekiwi", "stretch3", "unitree_g1", "turtlebot3", "holybro_x500"):
        assert refusal(case, mobile), mobile


@pytest.mark.parametrize("case, thing, spans, path, tilts", [
    ("dg-01", "blue_mug", (0, 0, 0), 0.12, (0, 5)),  # round on a turntable
    ("dg-02", "red_module", (0.18, 0, 0), 0.3, (0, 5)), ("dg-02", "yellow_module", (0.18, 0, 0), 0.3, (0, 5)),  # to and fro
    ("dg-02", "fragile_vial", (0.18, 0, 0), 0.3, (0, 5)),
    ("dg-03", "micro_agv", (0.06, 0, 0), 0.22, (0, 5)), ("dg-03", "priority_parcel", (0.06, 0, 0), 0.22, (0, 8)),  # driven
    ("dg-04", "alloy_canister", (0.16, 0.12, 0.018), 0.4, (8, 32)),  # swinging, clear of the bench
    ("dg-05", "beacon_canister", (0, 0, 0.055), 0, (5, 24)), ("dg-05", "sample_canister", (0, 0, 0.055), 0, (5, 24))])  # at sea
def test_a_thing_moves_as_its_case_says_and_falls_off_nothing(case, thing, spans, path, tilts):
    at, up = [], []
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(load_case(CASES[case]), 0)
        for _ in range(60):
            plant.step(0.1)
            assert not plant.data.qfrc_applied.any() and not plant.data.xfrc_applied.any()  # nothing left to push twice
            truth = plant.truth()
            at.append(truth.pos[thing].copy())
            up.append(truth.object(thing, "up_z"))
    at = np.array(at)
    assert (np.ptp(at, axis=0) >= spans).all() and np.linalg.norm(np.diff(at[:, :2], axis=0), axis=1).sum() >= path
    assert tilts[0] <= math.degrees(math.acos(min(up))) <= tilts[1]
    assert case != "dg-04" or at[:, 2].min() > 1.08


def test_the_carrier_drives_on_its_bay_and_neither_in_the_air_nor_on_the_charger():
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        for put_at, seconds, drives in ((None, 0.5, True), ((2.14, 2.08, 1.15), 0.05, False), ((2.28, 1.72, 0.864), 0.5, False)):
            plant.reset(load_case(CASES["dg-03"]), 0)
            plant.step(1.5)
            carrier = plant.data.joint(plant.model.body(plant.object_bodies["micro_agv"]).jntadr[0])
            if put_at is not None:
                carrier.qpos[:], carrier.qvel[:] = [*put_at, 1.0, 0.0, 0.0, 0.0], 0.0
                mujoco.mj_forward(plant.model, plant.data)
            start = carrier.qpos[:2].copy()
            plant.step(seconds)
            assert (math.dist(carrier.qpos[:2], start) > 1e-3) is drives, put_at


def test_a_franka_can_pluck_the_swinging_canister(tmp_path):
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        result = run_episode(plant, load_case(CASES["dg-04"]), 0, fr3_tasks.Script(plant), out_dir=tmp_path, clock="fast")
    assert result["success"] is True, result


def test_an_so101_can_take_the_mug_off_the_turning_table_by_its_servos_bus_alone(held_so101):
    with closing(MujocoPlant()) as plant:
        plant.build(load_case(CASES["dg-01"]), 0)
        referee = Referee(load_case(CASES["dg-01"]), plant.world)
        referee.begin(0.0)
        m, d, servos = plant.model, plant.data, plant.adapters["robot"].servos
        bus, tick = sts3215.Bus(list(servos.values())), 0.05
        joints = [m.joint(f"robot/{name}") for name in ALL_JOINTS]
        for sid in servos:
            bus.feed(_write(sid, sts3215.TORQUE, 1))
        for register, *data in ((sts3215.P_COEFFICIENT, 28), (sts3215.MAX_TORQUE_LIMIT, 750 & 0xFF, 750 >> 8),
                                (sts3215.PROTECTION_CURRENT, 450 & 0xFF, 450 >> 8), (sts3215.OVERLOAD_TORQUE, 55)):
            bus.feed(_write(6, register, *data))

        def mug() -> np.ndarray:
            return np.array(plant.truth().pos["blue_mug"], float)

        def arm(point, pitch_weight: float = 0.02) -> np.ndarray:
            return _ik(m, d, np.asarray(point), pitch_weight=pitch_weight, tip_z=0.008)

        def hold(goal, grip: float, seconds: float = tick) -> None:
            for (sid, servo), joint, rad in zip(servos.items(), joints, (*goal, grip)):
                share = np.clip((rad - joint.range[0]) / np.ptp(joint.range), 0.0, 1.0)
                steps = round(servo.range_min + share * (servo.range_max - servo.range_min))
                bus.feed(_write(sid, sts3215.GOAL_POS, steps & 0xFF, steps >> 8))
            for _ in range(round(seconds / tick)):
                plant.step(tick)
                referee.update(plant.truth())

        def go(goal, grip: float, ramp_s: float, hold_s: float) -> None:
            start = np.array([d.qpos[joint.qposadr[0]] for joint in joints])
            for k in range(1, round(ramp_s / tick) + 1):
                *between, jaw = start + (np.array([*goal, grip]) - start) * k * tick / ramp_s
                hold(between, jaw)
            hold(goal, grip, hold_s)

        def track(height: float, grip: float, ahead_s: float = 0.08) -> None:
            """A tick toward `height` over where the mug will be."""
            nonlocal before
            at = mug()
            hold(arm(at + (at - before) * (ahead_s / tick) + [0, 0, height]), grip)
            before = at

        opened, shut = 1.15, -0.10
        ready = arm([2.24, 1.97, 0.955])
        go(ready, opened, 1.0, 0.35)
        while math.dist(mug()[:2], (2.20, 1.72)) > 0.285 or mug()[1] > 2.0:  # until it comes round into reach
            assert d.time < 20.0
            hold(ready, opened)
        before = mug()
        hold(ready, opened)
        for _ in range(40):
            track(0.055, opened)
            if math.dist(d.site("robot/gripperframe").xpos[:2], before[:2]) < 0.012:
                break
        for height in (0.032, 0.014, 0.004):
            for _ in range(4):
                track(height, opened)
        for grip in np.linspace(opened, shut, 11)[1:]:
            track(0.004, grip, ahead_s=0.05)
        go(arm(mug() + [0, 0, 0.058]), shut, 0.5, 0.25)
        lifted = plant.truth()
        assert lifted.touching("robot", "blue_mug") and not lifted.object("blue_mug", "touching_static")
        over, place = arm([1.98, 1.88, 0.95]), arm([1.98, 1.88, 0.892], pitch_weight=0.04)
        go(over, shut, 0.8, 0.2)
        go(place, shut, 0.6, 0.25)
        go(place, 1.05, 0.35, 0.2)
        go(over, 1.05, 0.5, 2.4)
    assert referee.result()["success"] is True, referee.result()
