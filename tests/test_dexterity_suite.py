"""The `dexterity` suite: its tasks load and score, its jaws grip as their materials do, and an SO-101 can do them."""
from __future__ import annotations

import math
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.referee import Referee
from rtb.bench.suites import audit_suite, resolve_suite_bench, suite_info
from rtb.kits import sts3215
from rtb.mujoco.plant import MujocoPlant

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "suites" / "dexterity" / "cases"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_JOINTS = [*ARM_JOINTS, "gripper"]


def _write(sid: int, addr: int, *data: int) -> bytes:
    body = bytes([sid, len(data) + 3, sts3215.WRITE, addr, *data])
    return b"\xff\xff" + body + bytes([sts3215.checksum(body)])


def _ik(m, d, tip, jaw_yaw=None, pitch_weight=0.04, tip_z=-0.010):
    """The arm's joints that bring the fingertips, `tip_z` along the hand, to `tip`, pointing down, the jaws along
    `jaw_yaw` or its opposite."""
    d_ik = mujoco.MjData(m)
    d_ik.qpos[:] = d.qpos[:]
    site = m.site("robot/gripperframe").id
    joints = [m.joint(f"robot/{n}") for n in ARM_JOINTS]
    qadrs, dadrs = [j.qposadr[0] for j in joints], [j.dofadr[0] for j in joints]
    lo, hi = np.array([j.range for j in joints]).T
    local = np.array([0.003, 0.0, tip_z])
    for _ in range(250):
        mujoco.mj_forward(m, d_ik)
        rot = d_ik.site_xmat[site].reshape(3, 3)
        off = tip - (d_ik.site_xpos[site] + rot @ local)
        turn = np.cross(rot[:, 0], [0.0, 0.0, -1.0]) * pitch_weight
        flat = rot[:, 2] * [1.0, 1.0, 0.0]
        if jaw_yaw is not None and np.linalg.norm(flat) > 1e-4:
            flat /= np.linalg.norm(flat)
            along = np.array([math.cos(jaw_yaw), math.sin(jaw_yaw), 0.0])
            turn = turn + np.cross(flat, along if flat @ along >= 0 else -along) * 0.04
        if np.linalg.norm(off) < 5e-4 and np.linalg.norm(turn) < 5e-4:
            break
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jac(m, d_ik, jp, jr, d_ik.site_xpos[site] + rot @ local, int(m.site_bodyid[site]))
        jac = np.vstack([jp[:, dadrs], jr[:, dadrs] * max(pitch_weight, 0.04)])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(6), np.concatenate([off, turn]))
        d_ik.qpos[qadrs] = np.clip(d_ik.qpos[qadrs] + np.clip(dq, -0.20, 0.20), lo, hi)
    return d_ik.qpos[qadrs].copy()


def test_every_task_of_the_suite_is_found_scores_nothing_for_nothing_and_shows_a_picture():
    info = suite_info("dexterity")
    assert info["total_tasks"] == 4 and set(info["robots"]) == {"so101", "b601"}
    assert resolve_suite_bench("dexterity").is_file() and resolve_suite_bench("dexterity-so101").is_file()
    audit = audit_suite("dexterity", check_cameras=True)
    assert audit["all_passed"] is True and audit["total"] == 4, audit
    for task in audit["results"]:
        assert task["inaction_score"] == 0.0 and task["milestones"] >= 4 and task["camera_std"] > 5.0, task


@pytest.mark.parametrize("name, low, high", [
    ("dex-01-block-place-so101", 0.28, 0.42),  # bare PLA on wood
    ("dex-02-thin-knife-align-so101", 0.24, 0.36),  # bare PLA on a matte plastic handle
    ("dex-03-cutlery-setting-so101", 0.24, 0.36),
    ("dex-04-cutlery-setting-b601", 0.65, 0.92),  # rubber jaws on matte plastic
])
def test_the_jaws_grip_as_their_material_does(name, low, high):
    with closing(MujocoPlant()) as plant:
        plant.build(load_case(CASES / f"{name}.yaml"), 0)
        frictions = {round(float(mu), 3) for mu in plant.model.pair_friction[:, 0]}
        assert any(low <= mu <= high for mu in frictions), frictions


@pytest.mark.parametrize("name, thing, target, yaw, z_bias, tip_z", [
    ("dex-01-block-place-so101", "red_block", (2.40, 2.18), None, 0.002, 0.008),
    ("dex-02-thin-knife-align-so101", "dinner_knife", (2.37, 2.18), math.pi / 2, -0.002, -0.010),
])
def test_an_so101_can_do_the_task_by_its_servos_bus_alone(name, thing, target, yaw, z_bias, tip_z):
    """A wood block, and a thin knife to be laid at an angle: grasped, lifted, carried and let go with the servos'
    own registers, and judged by the case's referee."""
    case = load_case(CASES / f"{name}.yaml")
    with closing(MujocoPlant()) as plant:
        plant.build(case, 0)
        referee = Referee(case, plant.world)
        referee.begin(0.0)
        m, d, kit = plant.model, plant.data, plant.adapters["robot"]
        bus = sts3215.Bus(list(kit.servos.values()))
        joints = [m.joint(f"robot/{n}") for n in ALL_JOINTS]
        qadrs = [j.qposadr[0] for j in joints]
        for sid in range(1, 7):
            bus.feed(_write(sid, sts3215.TORQUE, 1))
        for register, *data in ((sts3215.P_COEFFICIENT, 28), (sts3215.MAX_TORQUE_LIMIT, 750 & 0xFF, 750 >> 8),
                                (sts3215.PROTECTION_CURRENT, 450 & 0xFF, 450 >> 8), (sts3215.OVERLOAD_TORQUE, 55)):
            bus.feed(_write(6, register, *data))

        def run(seconds: float) -> None:
            for _ in range(round(seconds / 0.05)):
                plant.contacts.clear()
                for _ in range(round(0.05 / m.opt.timestep)):
                    kit.arm_servos.sense()
                    kit.arm_servos.follow(m.opt.timestep)
                    plant.underfoot.sync(m, d)
                    mujoco.mj_step(m, d)
                    plant.contacts.collect(d)
                referee.update(plant.truth())

        def go(arm, grip: float, ramp_s: float, hold_s: float) -> None:
            start, goal, ticks = d.qpos[qadrs].copy(), np.array([*arm, grip]), round(ramp_s / 0.05)
            for k in range(1, ticks + 1):
                for sid, (joint, rad) in enumerate(zip(joints, start + (goal - start) * k / ticks), 1):
                    servo, (lo, hi) = kit.servos[sid], joint.range
                    share = min(max((rad - lo) / (hi - lo), 0.0), 1.0)
                    steps = round(servo.range_min + share * (servo.range_max - servo.range_min))
                    bus.feed(_write(sid, sts3215.GOAL_POS, steps & 0xFF, steps >> 8))
                run(0.05)
            run(hold_s)

        run(0.2)
        s = plant.truth()
        at = np.array(s.pos[thing], dtype=float)
        pinch = 0.0 if yaw is None else s.object(thing, "yaw") + math.pi / 2
        laid = 0.0 if yaw is None else yaw + math.pi / 2
        there = np.array([*target, at[2]])
        opened, shut = 0.9, -0.10
        go(_ik(m, d, at + [0, 0, 0.055], pinch, 0.02, tip_z), opened, 0.7, 0.25)
        grasp = _ik(m, d, at + [0, 0, z_bias], pinch, tip_z=tip_z)
        go(grasp, opened, 0.5, 0.25)
        go(grasp, shut, 0.4, 0.3)
        kit.arm_servos.sense()
        assert kit.servos[6].telemetry()["current_a"] > 0.8, "no grip current"
        go(_ik(m, d, at + [0, 0, 0.06], pinch, 0.02, tip_z), shut, 0.7, 0.3)
        s = plant.truth()
        assert s.touching("robot", thing) and not s.object(thing, "touching_static")
        over = _ik(m, d, there + [0, 0, 0.06], laid, 0.02, tip_z)
        go(over, shut, 1.0, 0.3)
        place = _ik(m, d, there + [0, 0, 0.008], laid, tip_z=tip_z)
        go(place, shut, 0.6, 0.25)
        go(place, opened, 0.3, 0.2)
        go(over, opened, 0.5, 2.4)
    result = referee.result()
    assert result["success"] is True, result
    assert result["score"]["value"] == pytest.approx(1 - 0.05 * result["time_to_success_s"] / case.limit_s, abs=1e-4)
