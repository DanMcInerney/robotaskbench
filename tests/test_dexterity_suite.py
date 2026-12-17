"""End-to-end validation for the `dexterity` fine-manipulation suite (`physics: calibrated`).

Verifies:
  1. Suite discovery, manifest integrity, `rtb suite info`, and `audit_suite("dexterity")` (4/4 pass,
     `inaction_score == 0.0`, >= 4 milestones per task, non-blank Filament PBR cameras).
  2. Every case compiles with `physics: calibrated`, active pairwise material tribology (`model.npair > 0`),
     and live Feetech STS3215 actuator dynamics / telemetry on `so101` (and rubberized jaws on `b601`).
  3. Physical solvability under full `physics: calibrated`: closed-loop Jacobian IK + STS3215 bus control
     achieves `success == True, progress == 1.0` on both `dex-01-block-place-so101` (32 mm wood block)
     and `dex-02-thin-knife-align-so101` (sculpted Laguiole dinner knife with 90 deg +/- 20 deg alignment).
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.referee import Referee
from rtb.bench.suites import audit_suite, list_suites, resolve_suite_bench, suite_info
from rtb.kits import sts3215
from rtb.mujoco.plant import MujocoPlant

ROOT = Path(__file__).resolve().parents[1]
SUITE_DIR = ROOT / "suites" / "dexterity"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_JOINTS = [*ARM_JOINTS, "gripper"]


def _write_pkt(sid: int, addr: int, data: list[int]) -> bytes:
    body = bytes([sid, len(data) + 3, sts3215.WRITE, addr, *data])
    return b"\xff\xff" + body + bytes([sts3215.checksum(body)])


def _rad_to_steps(m, jid: int, servo, rad: float) -> int:
    lo, hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
    frac = max(0.0, min(1.0, (rad - lo) / (hi - lo)))
    return int(round(servo.range_min + frac * (servo.range_max - servo.range_min)))


def _solve_so101_ik(m, d, target_tip_pos, jaw_yaw=None, pitch_weight=0.04, yaw_weight=0.04, tip_z_local=-0.010):
    d_ik = mujoco.MjData(m)
    d_ik.qpos[:] = d.qpos[:]
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robot/gripperframe")
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}") for n in ARM_JOINTS]
    qadrs = [int(m.jnt_qposadr[j]) for j in jids]
    dadrs = [int(m.jnt_dofadr[j]) for j in jids]
    lo = np.array([m.jnt_range[j, 0] for j in jids])
    hi = np.array([m.jnt_range[j, 1] for j in jids])
    tip_offset_local = np.array([0.003, 0.0, tip_z_local])

    for _ in range(250):
        mujoco.mj_forward(m, d_ik)
        p_site = d_ik.site_xpos[sid]
        R = d_ik.site_xmat[sid].reshape(3, 3)
        p_tip = p_site + R @ tip_offset_local
        ep = target_tip_pos - p_tip
        ew = np.cross(R[:, 0], np.array([0.0, 0.0, -1.0])) * pitch_weight
        if jaw_yaw is not None:
            z_cur = R[:, 2].copy()
            z_cur[2] = 0.0
            n = np.linalg.norm(z_cur)
            if n > 1e-4:
                z_cur /= n
                z_des = np.array([math.cos(jaw_yaw), math.sin(jaw_yaw), 0.0])
                if np.dot(z_cur, z_des) < 0:
                    z_des = -z_des
                ew = ew + np.cross(z_cur, z_des) * yaw_weight
        Jp = np.zeros((3, m.nv))
        Jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d_ik, Jp, Jr, sid)
        r = R @ tip_offset_local
        rx = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
        Jtip = Jp[:, dadrs] - rx @ Jr[:, dadrs]
        J = np.vstack([Jtip, Jr[:, dadrs] * max(pitch_weight, yaw_weight, 1e-3)])
        err = np.concatenate([ep, ew])
        if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(ew) < 5e-4:
            break
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), err)
        q = np.clip(np.array([d_ik.qpos[a] for a in qadrs]) + np.clip(dq, -0.20, 0.20), lo, hi)
        for a, val in zip(qadrs, q):
            d_ik.qpos[a] = val
    return np.array([d_ik.qpos[a] for a in qadrs])


@pytest.mark.xdist_group("render")
def test_dexterity_suite_discovery_and_audit():
    names = {s["name"] for s in list_suites()}
    assert "dexterity" in names
    info = suite_info("dexterity")
    assert info["total_tasks"] == 4
    assert set(info["robots"]) == {"so101", "b601"}
    assert resolve_suite_bench("dexterity").is_file()
    assert resolve_suite_bench("dexterity-so101").is_file()

    aud = audit_suite("dexterity", check_cameras=True)
    assert aud["all_passed"] is True, aud
    assert aud["total"] == 4 and aud["failed"] == 0
    for r in aud["results"]:
        assert r["inaction_score"] == 0.0
        assert r["milestones"] >= 4
        assert r["camera_std"] > 5.0


def test_dexterity_physics_tribology_and_actuator_realism():
    expected_mu = {
        "dex-01-block-place-so101": (0.28, 0.42),  # bare PLA vs wood
        "dex-02-thin-knife-align-so101": (0.24, 0.36),  # bare PLA vs matte plastic handle
        "dex-03-cutlery-setting-so101": (0.24, 0.36),
        "dex-04-cutlery-setting-b601": (0.65, 0.92),  # B601 rubberized jaws vs matte plastic
    }
    for cid, (lo_mu, hi_mu) in expected_mu.items():
        case = load_case(SUITE_DIR / "cases" / f"{cid}.yaml")
        assert case.physics == "calibrated"
        plant = MujocoPlant()
        try:
            plant.build(case, 0)
            m = plant.model
            assert m.npair > 0
            mus = [float(m.pair_friction[pid, 0]) for pid in range(m.npair)]
            assert any(lo_mu <= mu <= hi_mu for mu in mus), f"{cid}: expected jaw mu in [{lo_mu}, {hi_mu}], got {set(round(x,3) for x in mus)}"
        finally:
            plant.close()


@pytest.mark.parametrize(
    "case_file,obj_name,target_xy,target_yaw,z_bias,tip_z_local",
    [
        ("dex-01-block-place-so101.yaml", "red_block", (2.40, 2.18), None, 0.002, 0.008),
        ("dex-02-thin-knife-align-so101.yaml", "dinner_knife", (2.37, 2.18), math.pi / 2, -0.002, -0.010),
    ],
)
def test_dexterity_so101_physically_solvable_under_sts3215_and_tribology(
    case_file, obj_name, target_xy, target_yaw, z_bias, tip_z_local
):
    """Prove both Tier 1 (wood block) and Tier 2 (thin oriented knife) are physically solvable with
    real STS3215 registers, pairwise PLA tribology, and full Referee milestone + hold scoring."""
    case = load_case(SUITE_DIR / "cases" / case_file)
    plant = MujocoPlant()
    try:
        plant.build(case, 0)
        ref = Referee(case, plant.world)
        ref.begin(0.0)
        m, d = plant.model, plant.data
        dt = float(m.opt.timestep)
        kit = plant.adapters["robot"]
        bus = sts3215.Bus(list(kit.servos.values()))

        all_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}") for n in ALL_JOINTS]
        arm_qadrs = [int(m.jnt_qposadr[j]) for j in all_jids[:5]]
        grip_qadr = int(m.jnt_qposadr[all_jids[5]])

        for sid_i in range(1, 7):
            bus.feed(_write_pkt(sid_i, sts3215.TORQUE, [1]))
        bus.feed(_write_pkt(6, sts3215.P_COEFFICIENT, [28]))
        bus.feed(_write_pkt(6, sts3215.MAX_TORQUE_LIMIT, [750 & 0xFF, 750 >> 8]))
        bus.feed(_write_pkt(6, sts3215.PROTECTION_CURRENT, [450 & 0xFF, 450 >> 8]))
        bus.feed(_write_pkt(6, sts3215.OVERLOAD_TORQUE, [55]))

        def step_sim(hold_s: float):
            sub_per_tick = max(1, int(round(0.05 / dt)))
            for _ in range(max(1, int(round(hold_s / 0.05)))):
                plant.contacts.clear()
                for _ in range(sub_per_tick):
                    kit.arm_servos.sense()
                    kit.arm_servos.follow(dt)
                    plant.surface_friction.sync(m, d)
                    mujoco.mj_step(m, d)
                    plant.contacts.collect(d)
                ref.update(plant.truth())

        def cmd_q(q5, grip_rad, hold_s=0.35, ramp_s=0.7):
            cur_q = np.array([float(d.qpos[a]) for a in arm_qadrs])
            cur_g = float(d.qpos[grip_qadr])
            n_ramp = max(1, int(round(ramp_s / 0.05)))
            for k in range(1, n_ramp + 1):
                a = k / n_ramp
                qk = (1 - a) * cur_q + a * q5
                gk = (1 - a) * cur_g + a * grip_rad
                for idx, rad in enumerate(qk, start=1):
                    st = _rad_to_steps(m, all_jids[idx - 1], kit.servos[idx], float(rad))
                    bus.feed(_write_pkt(idx, sts3215.GOAL_POS, [st & 0xFF, st >> 8]))
                st6 = _rad_to_steps(m, all_jids[5], kit.servos[6], float(gk))
                bus.feed(_write_pkt(6, sts3215.GOAL_POS, [st6 & 0xFF, st6 >> 8]))
                step_sim(0.05)
            if hold_s > 0:
                step_sim(hold_s)

        step_sim(0.2)
        st0 = plant.truth()
        obj_p = np.array(st0.pos[obj_name], dtype=float)
        obj_yaw = float(st0.extra.get("objects", {}).get(obj_name, {}).get("yaw", 0.0))
        pinch_yaw = obj_yaw + math.pi / 2 if target_yaw is not None else 0.0
        place_yaw = (target_yaw + math.pi / 2) if target_yaw is not None else 0.0

        q_above = _solve_so101_ik(m, d, obj_p + [0, 0, 0.055], jaw_yaw=pinch_yaw, pitch_weight=0.02, tip_z_local=tip_z_local)
        cmd_q(q_above, 0.9, hold_s=0.25, ramp_s=0.7)

        q_grasp = _solve_so101_ik(m, d, np.array([obj_p[0], obj_p[1], obj_p[2] + z_bias]), jaw_yaw=pinch_yaw, tip_z_local=tip_z_local)
        cmd_q(q_grasp, 0.9, hold_s=0.25, ramp_s=0.5)
        cmd_q(q_grasp, -0.10, hold_s=0.3, ramp_s=0.4)

        kit.arm_servos.sense()
        assert kit.servos[6].telemetry()["current_a"] > 0.8, "expected measurable STS3215 grip current on object"

        q_lift = _solve_so101_ik(m, d, np.array([obj_p[0], obj_p[1], obj_p[2] + 0.06]), jaw_yaw=pinch_yaw, pitch_weight=0.02, tip_z_local=tip_z_local)
        cmd_q(q_lift, -0.10, hold_s=0.3, ramp_s=0.7)
        st_lift = plant.truth()
        assert st_lift.touching("robot", obj_name) and not st_lift.object(obj_name, "touching_static")

        q_over = _solve_so101_ik(m, d, np.array([target_xy[0], target_xy[1], obj_p[2] + 0.06]), jaw_yaw=place_yaw, pitch_weight=0.02, tip_z_local=tip_z_local)
        cmd_q(q_over, -0.10, hold_s=0.3, ramp_s=1.0)
        q_place = _solve_so101_ik(m, d, np.array([target_xy[0], target_xy[1], obj_p[2] + 0.008]), jaw_yaw=place_yaw, tip_z_local=tip_z_local)
        cmd_q(q_place, -0.10, hold_s=0.25, ramp_s=0.6)
        cmd_q(q_place, 0.9, hold_s=0.2, ramp_s=0.3)
        cmd_q(q_over, 0.9, hold_s=2.4, ramp_s=0.5)

        res = ref.result()
        assert res["success"] is True, res
        assert res["score"]["value"] == pytest.approx(1 - 0.05 * res["time_to_success_s"] / case.limit_s, abs=1e-4)
    finally:
        plant.close()
