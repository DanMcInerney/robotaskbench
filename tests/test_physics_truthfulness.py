"""Physics-truthfulness regression gates across all RTB robots, articulated props, and sensor cameras.

Enforces hard physical invariants so arcade/telekinetic bugs can never regress into RTB:
1. Ground robots (unitree_go2, unitree_g1, delivery_rover, stretch3) must stand & move on real actuators
   with ZERO anti-gravity lift or telekinetic root xfrc_applied and genuine ground-contact normal force.
2. Quadrotors (scout_drone / Skydio X2) must fly via real MuJoCo rotor thrust actuators (`data.ctrl`) with
   coupled thrust-vector pitching/rolling (no arcade world-frame UFO forces).
3. Zero severe self-penetration on delivery_rover (even at full +/-0.52 rad steering lock) and articulated drawers.
4. Manipulators (franka_panda, aloha) align fingertips vertically and physically pinch & lift objects under physics calibrated.
5. FastMuJoCoCamera honors `lens: fisheye` (222-degree Double-Sphere circular image with black corners).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.mujoco.plant import MujocoPlant


def _ground_contact_force(model: mujoco.MjModel, data: mujoco.MjData, rbodies: set[int]) -> tuple[int, float]:
    cnt = 0
    fn = 0.0
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
        if (b1 in rbodies) != (b2 in rbodies):
            mujoco.mj_contactForce(model, data, ci, cf)
            if cf[0] > 0.1:
                cnt += 1
                fn += float(cf[0])
    return cnt, fn


def _min_self_penetration(model: mujoco.MjModel, data: mujoco.MjData, bodies: set[int]) -> float:
    worst = 0.0
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
        if b1 in bodies and b2 in bodies:
            worst = min(worst, float(con.dist))
    return worst


@pytest.mark.parametrize(
    ("case_path", "cmd", "min_dist_m", "max_tilt_deg"),
    [
        (
            "suites/standard/cases/task-21-trail-fisheye-forage.yaml",
            {"verb": "move_by_speed", "vx": 0.9, "vy": 0.0, "yaw_rate": 0.0, "ttl_s": 5.0},
            1.2,
            18.0,
        ),
        (
            "suites/standard/cases/task-11-office-adaptive-mission.yaml",
            {"verb": "move_by_speed", "vx": 0.5, "vy": 0.0, "yaw_rate": 0.0, "ttl_s": 5.0},
            0.7,
            18.0,
        ),
        (
            "suites/standard/cases/task-14-lot-ackermann-parking.yaml",
            {"verb": "move_by_speed", "vx": 1.6, "vy": 0.0, "yaw_rate": 0.35, "ttl_s": 5.0},
            2.5,
            8.0,
        ),
        (
            "suites/standard/cases/task-10-hospital-pharmacy-loop.yaml",
            {"verb": "move_by_speed", "vx": 0.6, "vy": 0.0, "yaw_rate": 0.0, "ttl_s": 5.0},
            0.8,
            8.0,
        ),
    ],
)
def test_ground_robots_zero_xfrc_and_real_ground_contact(
    case_path: str, cmd: dict, min_dist_m: float, max_tilt_deg: float
) -> None:
    case = load_case(case_path)
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        plant.build(case, 0)
        plant.reset(case, 0)
        m, d = plant.model, plant.data
        r = next(iter(plant.adapters.values()))
        assert r.name != "?", "ImportedRobot must expose its real traits.name, not '?'"
        rb = r.view.root
        rbodies = set(r.view.bodies)
        mg = sum(float(m.body_mass[b]) for b in rbodies) * 9.81

        # Zero severe self-penetration at spawn
        assert _min_self_penetration(m, d, rbodies) >= -0.012

        # 1. Idle standing check: grounded, full body weight supported by contacts, zero xfrc_applied
        z0 = float(d.xpos[rb][2])
        for _ in range(20):
            plant.step(0.05)
        con_idle, fn_idle = _ground_contact_force(m, d, rbodies)
        z_idle = float(d.xpos[rb][2])
        assert con_idle >= 1, f"{r.name} floating while idle (con=0)"
        assert fn_idle >= 0.65 * mg, f"{r.name} insufficient idle ground reaction {fn_idle:.1f}N vs mg={mg:.1f}N"
        assert abs(z_idle - z0) <= 0.06, f"{r.name} unexpected idle height drift {z0:.3f}->{z_idle:.3f}m"
        assert float(np.linalg.norm(d.xfrc_applied[rb])) < 1e-6, f"{r.name} non-zero idle xfrc_applied={d.xfrc_applied[rb]}"

        # 2. Active motion check: moves via real joint/wheel actuators with ZERO xfrc_applied & stays grounded
        plant.command(cmd)
        xy0 = d.xpos[rb][:2].copy()
        fn_samples: list[float] = []
        worst_tilt = 0.0
        for _ in range(70):  # 3.5 s
            plant.step(0.05)
            assert float(np.linalg.norm(d.xfrc_applied[rb])) < 1e-6, (
                f"{r.name} used forbidden xfrc_applied={d.xfrc_applied[rb]} during locomotion"
            )
            _, fn = _ground_contact_force(m, d, rbodies)
            fn_samples.append(fn)
            tilt = math.degrees(math.acos(float(np.clip(d.xmat[rb].reshape(3, 3)[2, 2], -1.0, 1.0))))
            worst_tilt = max(worst_tilt, tilt)
        dist = float(np.linalg.norm(d.xpos[rb][:2] - xy0))
        assert dist >= min_dist_m, f"{r.name} only traveled {dist:.2f}m (< {min_dist_m}m) on real actuators"
        assert float(np.mean(fn_samples)) >= 0.65 * mg, f"{r.name} mean ground contact force too low ({np.mean(fn_samples):.1f}N)"
        assert worst_tilt <= max_tilt_deg, f"{r.name} tipped to {worst_tilt:.1f}deg (> {max_tilt_deg}deg)"
    finally:
        plant.close()


def test_delivery_rover_zero_self_penetration_at_full_steering_lock() -> None:
    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        plant.build(case, 0)
        plant.reset(case, 0)
        r = next(iter(plant.adapters.values()))
        rbodies = set(r.view.bodies)
        for steer in (-0.52, 0.0, +0.52):
            plant.command({"verb": "drive_ackermann", "speed": 1.2, "steer": steer, "ttl_s": 2.0})
            for _ in range(15):
                plant.step(0.05)
                assert _min_self_penetration(plant.model, plant.data, rbodies) >= -0.008, (
                    f"delivery_rover wheel self-collision at steer={steer}"
                )
    finally:
        plant.close()


def test_scout_drone_uses_real_four_rotors_and_tilts_to_accelerate() -> None:
    case = load_case("suites/standard/cases/task-28-city-evasive-pursuit.yaml")
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        plant.build(case, 0)
        plant.reset(case, 0)
        m, d = plant.model, plant.data
        r = next(iter(plant.adapters.values()))
        rb = r.view.root
        assert len(r._rotor_aids) == 4, "Skydio X2 must bind its 4 physical site-thrust rotor actuators"

        # Spawns grounded (no 10cm drop)
        z0 = float(d.xpos[rb][2])
        for _ in range(10):
            plant.step(0.05)
        assert abs(float(d.xpos[rb][2]) - z0) < 0.02

        # Takeoff and sprint: thrust via data.ctrl > 0, genuine pitch/roll tilt >= 10 deg, zero xfrc torque
        plant.command({"verb": "move_to_point", "x": 30.5, "y": 14.0, "z": 4.0})
        max_tilt = 0.0
        max_rotor = 0.0
        for _ in range(70):
            plant.step(0.05)
            # xfrc_applied torques must stay strictly 0 (all attitude control comes from the 4 real rotors!)
            assert float(np.linalg.norm(d.xfrc_applied[rb, 3:6])) < 1e-6
            max_rotor = max(max_rotor, float(np.max(d.ctrl[r._rotor_aids])))
            tilt = math.degrees(math.acos(float(np.clip(d.xmat[rb].reshape(3, 3)[2, 2], -1.0, 1.0))))
            max_tilt = max(max_tilt, tilt)
        assert max_rotor > 2.5, "Skydio X2 rotor actuators were not driven"
        assert max_tilt >= 10.0, f"Skydio X2 accelerated without tilting ({max_tilt:.1f}deg) — arcade physics regression!"
        assert float(d.xpos[rb][2]) > 3.0 and float(d.xpos[rb][1]) > 8.0
    finally:
        plant.close()


@pytest.mark.parametrize(
    "case_path",
    [
        "suites/standard/cases/task-05-workshop-ft-kitting.yaml",
        "suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml",
    ],
)
def test_articulated_drawers_have_zero_initial_self_penetration(case_path: str) -> None:
    case = load_case(case_path)
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        plant.build(case, 0)
        plant.reset(case, 0)
        m, d = plant.model, plant.data
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            g1, g2 = m.geom(con.geom1).name, m.geom(con.geom2).name
            if "articulated/" in g1 and "articulated/" in g2:
                assert con.dist >= -0.005, f"Drawer self-penetration {con.dist:.4f}m between {g1} and {g2}"
    finally:
        plant.close()


def test_franka_panda_and_aloha_physically_grasp_and_lift_under_calibrated() -> None:
    for case_path, obj_name, arm in (
        ("suites/standard/cases/task-05-workshop-ft-kitting.yaml", "red_part", None),
        ("suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml", "scrap_block", "right"),
    ):
        case = load_case(case_path)
        plant = MujocoPlant(render=False, direct_dev=True)
        try:
            plant.build(case, 0)
            plant.reset(case, 0)
            op0 = np.array(plant.truth().pos[obj_name], dtype=float)

            def _send(cmd: dict) -> None:
                plant.command({**cmd, "arm": arm} if arm else cmd)

            _send({"verb": "grip", "close": False})
            _send({"verb": "move_hand_to", "x": float(op0[0]), "y": float(op0[1]), "z": float(op0[2]) + 0.14})
            for _ in range(30):
                plant.step(0.05)
            _send({"verb": "move_hand_to", "x": float(op0[0]), "y": float(op0[1]), "z": float(op0[2]) + 0.006})
            for _ in range(35):
                plant.step(0.05)
            _send({"verb": "grip", "close": True})
            for _ in range(20):
                plant.step(0.05)
            _send({"verb": "move_hand_to", "x": float(op0[0]), "y": float(op0[1]), "z": float(op0[2]) + 0.18})
            for _ in range(35):
                plant.step(0.05)
            op1 = np.array(plant.truth().pos[obj_name], dtype=float)
            assert (op1[2] - op0[2]) >= 0.10, f"{case.robot.name} failed to lift {obj_name}: dz={op1[2]-op0[2]:.3f}m"
        finally:
            plant.close()


@pytest.mark.parametrize("case_name,joint,arm", [
    ("task-05-workshop-ft-kitting", "finger_joint1", None),
    ("task-06-kitchen-bimanual-cleanup", "right/left_finger", "right"),
])
def test_a_hand_that_closed_on_nothing_opens_again(case_name: str, joint: str, arm: str | None) -> None:
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        case = load_case(f"suites/standard/cases/{case_name}.yaml")
        plant.build(case, 0)
        plant.reset(case, 0)
        fingers = []
        for close in (False, True, False):
            plant.command({"verb": "grip", "close": close, **({"arm": arm} if arm else {})})
            for _ in range(30):
                plant.step(0.05)
            fingers.append(plant.observe()["joints"][joint])
        opened, closed, reopened = fingers
        assert closed < opened - 0.02
        assert reopened == pytest.approx(opened, abs=0.002)
    finally:
        plant.close()


@pytest.mark.xdist_group("render")
def test_fast_camera_honors_fisheye_lens() -> None:
    from rtb.mujoco.fast_camera import FastMuJoCoCamera

    case = load_case("suites/standard/cases/task-21-trail-fisheye-forage.yaml")
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        plant.build(case, 0)
        plant.reset(case, 0)
        cam = FastMuJoCoCamera(plant, width=320, height=240)
        try:
            rgb = cam.render("front")
            assert rgb.shape == (240, 320, 3)
            # True 222-degree Double-Sphere fisheye renders a circular image with black corners outside the circle
            corners = [rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]]
            assert all(int(c.max()) == 0 for c in corners), f"Expected black fisheye corners, got {corners}"
            # Center of the circle must have live non-black scene pixels
            center = rgb[100:140, 140:180]
            assert float(center.mean()) > 15.0
        finally:
            cam.close()
    finally:
        plant.close()


@pytest.mark.parametrize("arm", ["left", "right"])
def test_bimanual_first_motion_follows_either_physical_gripper(arm):
    """A real actuator moves only one arm. Observe both tool sites independently of the grader's truth."""
    from contextlib import closing

    from rtb.core.episode import Episode

    case = load_case("suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml")
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        ep = Episode(plant, case, 0)
        for _ in range(20):
            ep.tick()
        moving = plant.data.site(f"robot/{arm}/gripper").xpos
        still = plant.data.site("robot/right/gripper" if arm == "left" else "robot/left/gripper").xpos
        start, other = moving.copy(), still.copy()
        x, y, z = start
        assert plant.command(dict(verb="move_hand_to", arm=arm, x=x, y=y, z=z - .12))["ok"]
        crossed = None
        for _ in range(30):
            ep.tick()
            assert np.linalg.norm(still - other) < .01
            if crossed is None and np.linalg.norm(moving - start) > .05:
                crossed = ep.t
        assert crossed is not None
        assert ep.result("one-arm")["first_motion_t"] == pytest.approx(crossed)
