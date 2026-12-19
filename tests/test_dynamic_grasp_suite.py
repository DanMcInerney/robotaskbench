"""End-to-end validation for the `dynamic_grasp` moving-object stationary-arm suite (`physics: calibrated`).

Verifies:
  1. Suite discovery (`dynamic_grasp` + `dynamic_grasp-3d`), manifest integrity, all 4 stationary arms
     (`so101`, `b601`, `franka_panda`, `aloha`), and live `audit_suite("dynamic_grasp")` (5/5 pass,
     `inaction_score == 0.0`, >= 5 milestones per task, non-blank Filament PBR third-person & ego cameras).
  2. Strict stationary-arm gating: every task refuses mobile robots (`lekiwi`, `stretch3`, `unitree_g1`,
     `turtlebot3`, `crazyflie`) via `rtb.core.abilities.refusal`.
  3. Genuine dynamic motion & stability across all 5 regimes (2D circular turntable, 2D linear shuttle +
     fragile upright vial, 2D non-periodic self-propelled micro-AGV + stacked parcel + lift/dock power cut,
     true 3D 2-DOF overhead swinging pendulum cradle, true 3D 3-DOF irregular heave-pitch-roll maritime wave deck).
  4. Actuator isolation & force hygiene: driven fixtures add zero actuators to `model.nu` and clean up
     `qfrc_applied` / `xfrc_applied` after every physics step.
  5. Physical solvability under `physics: calibrated`:
     - `dg-04-pendulum-pluck-franka` (true 3D swinging overhead pendulum pluck -> upright placement in tray -> `success=True`).
     - `dg-01-turntable-pick-so101` (live STS3215 servos + PLA jaw tribology tracking & placing spinning mug -> `success=True`).
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.bench.suites import audit_suite, list_suites, resolve_suite_bench, suite_info
from rtb.core.abilities import refusal
from rtb.core.case import Realism, load_case
from rtb.core.episode import Episode
from rtb.core.referee import Referee
from rtb.kits import sts3215
from rtb.mujoco.plant import MujocoPlant

ROOT = Path(__file__).resolve().parents[1]
SUITE_DIR = ROOT / "suites" / "dynamic_grasp"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_JOINTS = [*ARM_JOINTS, "gripper"]


def _write_pkt(sid: int, addr: int, data: list[int]) -> bytes:
    body = bytes([sid, len(data) + 3, sts3215.WRITE, addr, *data])
    return b"\xff\xff" + body + bytes([sts3215.checksum(body)])


def _rad_to_steps(m, jid: int, servo, rad: float) -> int:
    lo, hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
    frac = max(0.0, min(1.0, (rad - lo) / (hi - lo)))
    return int(round(servo.range_min + frac * (servo.range_max - servo.range_min)))


def _solve_so101_ik(m, d, target_tip_pos, pitch_weight=0.04, tip_z_local=0.008):
    d_ik = mujoco.MjData(m)
    d_ik.qpos[:] = d.qpos[:]
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robot/gripperframe")
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}") for n in ARM_JOINTS]
    qadrs = [int(m.jnt_qposadr[j]) for j in jids]
    dadrs = [int(m.jnt_dofadr[j]) for j in jids]
    lo = np.array([m.jnt_range[j, 0] for j in jids])
    hi = np.array([m.jnt_range[j, 1] for j in jids])
    tip_offset_local = np.array([0.003, 0.0, tip_z_local])

    for _ in range(220):
        mujoco.mj_forward(m, d_ik)
        p_site = d_ik.site_xpos[sid]
        R = d_ik.site_xmat[sid].reshape(3, 3)
        p_tip = p_site + R @ tip_offset_local
        ep = target_tip_pos - p_tip
        ew = np.cross(R[:, 0], np.array([0.0, 0.0, -1.0])) * pitch_weight
        Jp = np.zeros((3, m.nv))
        Jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d_ik, Jp, Jr, sid)
        r = R @ tip_offset_local
        rx = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
        Jtip = Jp[:, dadrs] - rx @ Jr[:, dadrs]
        J = np.vstack([Jtip, Jr[:, dadrs] * max(pitch_weight, 1e-3)])
        err = np.concatenate([ep, ew])
        if np.linalg.norm(ep) < 6e-4 and np.linalg.norm(ew) < 6e-4:
            break
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), err)
        q = np.clip(np.array([d_ik.qpos[a] for a in qadrs]) + np.clip(dq, -0.22, 0.22), lo, hi)
        for a, val in zip(qadrs, q):
            d_ik.qpos[a] = val
    return np.array([d_ik.qpos[a] for a in qadrs])


@pytest.mark.xdist_group("render")
def test_dynamic_grasp_suite_discovery_and_audit():
    names = {s["name"] for s in list_suites()}
    assert {"dynamic_grasp", "dynamic_grasp-3d"} <= names

    info = suite_info("dynamic_grasp")
    assert info["total_tasks"] == 5
    assert set(info["robots"]) == {"so101", "b601", "franka_panda", "aloha"}
    assert info["tiers"] == {"1": 1, "2": 1, "3": 1, "4": 1, "5": 1}
    assert resolve_suite_bench("dynamic_grasp").is_file()
    assert resolve_suite_bench("dynamic_grasp-3d").is_file()
    assert suite_info("dynamic_grasp-3d")["total_tasks"] == 2

    aud = audit_suite("dynamic_grasp", check_cameras=True)
    assert aud["all_passed"] is True, aud
    assert aud["total"] == 5 and aud["failed"] == 0
    assert aud["physics_calibrated_count"] == 5
    for r in aud["results"]:
        assert r["inaction_score"] == 0.0
        assert r["milestones"] >= 5
        assert r["camera_std"] > 5.0
        assert r["ego_camera_std"] > 5.0


def test_dynamic_grasp_stationary_arms_only():
    mobile_robots = ("lekiwi", "stretch3", "unitree_g1", "turtlebot3", "crazyflie")
    for cp in sorted((SUITE_DIR / "cases").glob("*.yaml")):
        case = load_case(cp)
        assert refusal(case, case.robot.name) == [], f"{case.id} refused its own stationary arm {case.robot.name}"
        for mob in mobile_robots:
            why = refusal(case, mob)
            assert why, f"{case.id} must refuse mobile robot {mob}"


def test_dynamic_grasp_motion_regimes_stability_and_force_hygiene():
    expected_nu = {"so101": 6, "b601": 7, "franka_panda": 8, "aloha": 14}
    cases = {p.stem: load_case(p) for p in sorted((SUITE_DIR / "cases").glob("*.yaml"))}

    for cid, case in cases.items():
        upd = {"limit_s": 6.0}
        if case.tasks:
            upd["tasks"] = [t.model_copy(update={"limit_s": 6.0}) for t in case.tasks]
        capped = case.model_copy(update=upd)
        plant = MujocoPlant(render=False, direct_dev=True)
        try:
            ep = Episode(plant, capped, 0, clock="fast", control_dt=0.1, label="motion_test")
            assert plant.model.nu == expected_nu[case.robot.name], (
                f"{cid}: driven fixtures must not add actuators to model.nu"
            )
            traj = {o.name: [] for o in case.objects}
            upzs = {o.name: [] for o in case.objects}
            try:
                for _ in range(60):  # 6.0 s
                    ep.tick()
                    assert float(np.max(np.abs(plant.data.qfrc_applied))) == 0.0
                    assert float(np.max(np.abs(plant.data.xfrc_applied))) == 0.0
                    st = plant.truth()
                    for o in case.objects:
                        traj[o.name].append(np.asarray(st.pos[o.name], float).copy())
                        upzs[o.name].append(float(st.object(o.name, "up_z")))
                res = ep.result("motion_test")
                assert res["success"] is False
                assert float((res.get("score") or {}).get("value", 0.0)) == 0.0
            finally:
                ep.close()
        finally:
            plant.close()

        spans = {k: np.ptp(np.asarray(v), axis=0) for k, v in traj.items()}
        max_tilt = {
            k: math.degrees(math.acos(max(-1.0, min(1.0, float(min(v)))))) for k, v in upzs.items()
        }

        if cid == "dg-01-turntable-pick-so101":
            assert math.hypot(spans["blue_mug"][0], spans["blue_mug"][1]) >= 0.08
            assert max_tilt["blue_mug"] < 5.0
        elif cid == "dg-02-conveyor-sort-b601":
            assert spans["red_module"][0] >= 0.18
            assert spans["yellow_module"][0] >= 0.18
            assert max_tilt["fragile_vial"] < 5.0
        elif cid == "dg-03-agv-transfer-aloha":
            arr = np.asarray(traj["micro_agv"])
            path_len = float(np.sum(np.linalg.norm(np.diff(arr[:, :2], axis=0), axis=1)))
            assert path_len >= 0.22
            assert spans["micro_agv"][0] >= 0.06 or spans["micro_agv"][1] >= 0.06
            assert max_tilt["micro_agv"] < 5.0
            assert max_tilt["priority_parcel"] < 8.0
        elif cid == "dg-04-pendulum-pluck-franka":
            # True 3D motion: simultaneous X, Y, and Z excursion + 3D swing tilt suspended above bench
            assert spans["alloy_canister"][0] >= 0.16
            assert spans["alloy_canister"][1] >= 0.12
            assert spans["alloy_canister"][2] >= 0.018
            assert float(np.asarray(traj["alloy_canister"])[:, 2].min()) > 1.08
            assert 8.0 <= max_tilt["alloy_canister"] <= 32.0
        elif cid == "dg-05-wave-deck-transfer-aloha":
            # True 3D multi-axis maritime heave + pitch + roll
            for cname in ("beacon_canister", "sample_canister"):
                assert spans[cname][2] >= 0.055
                assert 5.0 <= max_tilt[cname] <= 24.0


def test_agv_propulsion_cuts_off_when_lifted_or_docked():
    """Verify micro-AGV applies zero propulsion force in mid-air or inside the static charging bay."""
    case = load_case(SUITE_DIR / "cases" / "dg-03-agv-transfer-aloha.yaml")
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        plant.build(case, 0)
        m, d = plant.model, plant.data
        bid = plant.object_bodies["micro_agv"]
        jid = int(m.body_jntadr[bid])
        qadr = int(m.jnt_qposadr[jid])
        dadr = int(m.jnt_dofadr[jid])

        # 1. Grounded inside active bay -> propulsion drives non-zero force before step
        plant.step(0.1)
        d.time = 1.5
        mujoco.mj_forward(m, d)
        plant._driven.before_step(m, d, plant.contacts)
        f_bay = float(np.linalg.norm(d.xfrc_applied[bid, :2]))
        assert abs(float(d.xfrc_applied[bid, 2])) == 0.0  # strictly horizontal traction only
        plant._driven.after_step(d)
        assert f_bay > 0.05

        # 2. Lifted into mid-air -> zero ground contact -> propulsion immediately cuts to 0
        d.qpos[qadr + 2] = 1.15
        d.qvel[dadr : dadr + 6] = 0.0
        mujoco.mj_forward(m, d)
        plant._driven.before_step(m, d, plant.contacts)
        assert float(np.linalg.norm(d.xfrc_applied[bid])) == 0.0
        plant._driven.after_step(d)

        # 3. Placed upright on the static charging bay outside powered bay bounds -> propulsion cuts to 0
        d.qpos[qadr : qadr + 3] = [2.28, 1.72, 0.864]
        d.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[dadr : dadr + 6] = 0.0
        mujoco.mj_forward(m, d)
        plant._driven.before_step(m, d, plant.contacts)
        assert float(np.linalg.norm(d.xfrc_applied[bid])) == 0.0
        plant._driven.after_step(d)
    finally:
        plant.close()


def test_dg04_pendulum_3d_physically_solvable_on_franka():
    """Prove Tier-4 true 3D overhead swinging pendulum pluck is physically solvable on Franka Panda."""
    case = load_case(SUITE_DIR / "cases" / "dg-04-pendulum-pluck-franka.yaml")
    # Use clean zero-delay tracking in the solvability unit test (calibrated physics + real 7-DOF Franka actuators)
    case = case.model_copy(update={"realism": Realism()})
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        plant.reset(case, 0)
        ref = Referee(case, plant.world)
        ref.begin(0.0)

        def step_and_judge(n_ticks: int, dt_tick: float = 0.05):
            for _ in range(n_ticks):
                plant.step(dt_tick)
                ref.update(plant.truth())

        # Let pendulum ramp up into full 3D swing (2.4 s) while positioning open gripper vertically above swing center
        down = [0.0, 0.0, -1.0]
        plant.command({"verb": "grip", "close": False})
        plant.command({"verb": "move_hand_to", "x": 2.26, "y": 2.08, "z": 1.28, "approach": down})
        step_and_judge(48)

        # Track the 3D moving canister overhead until aligned near a low-speed swing apex
        st = plant.truth()
        prev_p = np.asarray(st.pos["alloy_canister"], float)
        step_and_judge(1)
        for _ in range(120):
            st = plant.truth()
            p = np.asarray(st.pos["alloy_canister"], float)
            vel = (p - prev_p) / 0.05
            prev_p = p
            lead = p + vel * 0.10
            plant.command({"verb": "move_hand_to", "x": float(lead[0]), "y": float(lead[1]), "z": float(lead[2] + 0.095), "approach": down})
            step_and_judge(1)
            st2 = plant.truth()
            hand = np.asarray(st2.pos["hand"], float)
            p2 = np.asarray(st2.pos["alloy_canister"], float)
            if np.linalg.norm(hand[:2] - p2[:2]) < 0.020 and np.linalg.norm(vel) < 0.11:
                break

        # Plunge straight down onto the moving canister near apex while lead-tracking, then close immediately
        for _ in range(5):
            st = plant.truth()
            p = np.asarray(st.pos["alloy_canister"], float)
            vel = (p - prev_p) / 0.05
            prev_p = p
            lead = p + vel * 0.08
            plant.command({"verb": "move_hand_to", "x": float(lead[0]), "y": float(lead[1]), "z": float(lead[2] + 0.012), "approach": down})
            step_and_judge(1)

        plant.command({"verb": "grip", "close": True})
        for _ in range(8):
            st = plant.truth()
            p = np.asarray(st.pos["alloy_canister"], float)
            vel = (p - prev_p) / 0.05
            prev_p = p
            lead = p + vel * 0.06
            plant.command({"verb": "move_hand_to", "x": float(lead[0]), "y": float(lead[1]), "z": float(lead[2] + 0.012), "approach": down})
            step_and_judge(1)

        # Lift straight up clear of the swinging cradle and verify genuine mid-air `held`
        st = plant.truth()
        p = np.asarray(st.pos["alloy_canister"], float)
        plant.command({"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(p[2] + 0.14), "approach": down})
        step_and_judge(18)
        st_lifted = plant.truth()
        assert st_lifted.touching("robot", "alloy_canister") and not st_lifted.object("alloy_canister", "touching_static")
        assert float(st_lifted.pos["alloy_canister"][2]) > 1.16, st_lifted.pos["alloy_canister"]

        # Carry vertically over static inspection tray, set upright on tray floor (0.858 + 0.031 = 0.889), release, hold 2.2s
        plant.command({"verb": "move_hand_to", "x": 1.90, "y": 1.88, "z": 1.06, "approach": down})
        step_and_judge(30)
        plant.command({"verb": "move_hand_to", "x": 1.90, "y": 1.88, "z": 0.902, "approach": down})
        step_and_judge(24)
        plant.command({"verb": "grip", "close": False})
        step_and_judge(10)
        plant.command({"verb": "move_hand_to", "x": 1.90, "y": 1.88, "z": 1.08, "approach": down})
        step_and_judge(55)

        res = ref.result()
        assert res["success"] is True, res
    finally:
        plant.close()


def test_dg01_turntable_physically_solvable_on_so101():
    """Prove Tier-1 rotating lazy Susan mug pick is physically solvable on SO-101 with real STS3215 servos."""
    case = load_case(SUITE_DIR / "cases" / "dg-01-turntable-pick-so101.yaml")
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
        tip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robot/gripperframe")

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
                    if plant._driven is not None:
                        plant._driven.before_step(m, d, plant.contacts)
                    mujoco.mj_step(m, d)
                    if plant._driven is not None:
                        plant._driven.after_step(d)
                    plant.contacts.collect(d)
                ref.update(plant.truth())

        def send_q(q5, grip_rad):
            for idx, rad in enumerate(q5, start=1):
                st = _rad_to_steps(m, all_jids[idx - 1], kit.servos[idx], float(rad))
                bus.feed(_write_pkt(idx, sts3215.GOAL_POS, [st & 0xFF, st >> 8]))
            st6 = _rad_to_steps(m, all_jids[5], kit.servos[6], float(grip_rad))
            bus.feed(_write_pkt(6, sts3215.GOAL_POS, [st6 & 0xFF, st6 >> 8]))

        def cmd_q(q5, grip_rad, hold_s=0.25, ramp_s=0.6):
            cur_q = np.array([float(d.qpos[a]) for a in arm_qadrs])
            cur_g = float(d.qpos[grip_qadr])
            n_ramp = max(1, int(round(ramp_s / 0.05)))
            for k in range(1, n_ramp + 1):
                a = k / n_ramp
                send_q((1 - a) * cur_q + a * q5, (1 - a) * cur_g + a * grip_rad)
                step_sim(0.05)
            if hold_s > 0:
                step_sim(hold_s)

        # Unfold SO-101 to a reachable ready hover above the near turntable arc while it spins up
        q_ready = _solve_so101_ik(m, d, np.array([2.24, 1.97, 0.955]), pitch_weight=0.02)
        cmd_q(q_ready, 1.15, hold_s=0.35, ramp_s=1.0)
        p0 = np.asarray(plant.truth().pos["blue_mug"], float)
        step_sim(0.6)
        p1 = np.asarray(plant.truth().pos["blue_mug"], float)
        assert float(np.linalg.norm(p1[:2] - p0[:2])) > 0.012

        # Wait until the mug orbits into SO-101's comfortable front reach
        base_xy = np.array([2.20, 1.72])
        for _ in range(180):
            p_mug = np.asarray(plant.truth().pos["blue_mug"], float)
            if float(np.linalg.norm(p_mug[:2] - base_xy)) <= 0.285 and p_mug[1] <= 2.00:
                break
            step_sim(0.1)

        # Hover directly over the moving mug until tip XY is well-aligned before descending
        p_prev = np.asarray(plant.truth().pos["blue_mug"], float)
        step_sim(0.05)
        for _ in range(40):
            p_cur = np.asarray(plant.truth().pos["blue_mug"], float)
            vel = (p_cur - p_prev) / 0.05
            p_prev = p_cur
            target = p_cur + vel * 0.08 + np.array([0.0, 0.0, 0.055])
            send_q(_solve_so101_ik(m, d, target, pitch_weight=0.02), 1.15)
            step_sim(0.05)
            if float(np.linalg.norm(d.site_xpos[tip_sid][:2] - p_cur[:2])) < 0.012:
                break

        # Descend smoothly over the moving mug with open jaws, then pinch while velocity-tracking
        for z_off in (0.032, 0.014, 0.004):
            for _ in range(4):
                p_cur = np.asarray(plant.truth().pos["blue_mug"], float)
                vel = (p_cur - p_prev) / 0.05
                p_prev = p_cur
                target = p_cur + vel * 0.08 + np.array([0.0, 0.0, z_off])
                send_q(_solve_so101_ik(m, d, target, pitch_weight=0.02), 1.15)
                step_sim(0.05)

        for k in range(10):
            p_cur = np.asarray(plant.truth().pos["blue_mug"], float)
            vel = (p_cur - p_prev) / 0.05
            p_prev = p_cur
            target = p_cur + vel * 0.05 + np.array([0.0, 0.0, 0.004])
            g_k = 1.15 - (k + 1) * (1.25 / 10.0)
            send_q(_solve_so101_ik(m, d, target, pitch_weight=0.02), g_k)
            step_sim(0.05)

        # Lift mug cleanly off the moving turntable
        p_cur = np.asarray(plant.truth().pos["blue_mug"], float)
        q_lift = _solve_so101_ik(m, d, p_cur + np.array([0.0, 0.0, 0.058]), pitch_weight=0.02)
        cmd_q(q_lift, -0.10, hold_s=0.25, ramp_s=0.5)
        st_lift = plant.truth()
        assert st_lift.touching("robot", "blue_mug") and not st_lift.object("blue_mug", "touching_static")
        assert float(st_lift.pos["blue_mug"][2]) > 0.94, st_lift.pos["blue_mug"]

        # Carry to static blue drop tray, place upright, release, retreat, and hold 2.2s
        q_over = _solve_so101_ik(m, d, np.array([1.98, 1.88, 0.95]), pitch_weight=0.02)
        cmd_q(q_over, -0.10, hold_s=0.2, ramp_s=0.8)
        q_place = _solve_so101_ik(m, d, np.array([1.98, 1.88, 0.892]), pitch_weight=0.04)
        cmd_q(q_place, -0.10, hold_s=0.25, ramp_s=0.6)
        cmd_q(q_place, 1.05, hold_s=0.2, ramp_s=0.35)
        cmd_q(q_over, 1.05, hold_s=2.4, ramp_s=0.5)

        res = ref.result()
        assert res["success"] is True, res
    finally:
        plant.close()
