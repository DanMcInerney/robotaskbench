"""Exercise both body models, actuator telemetry, sensor returns and recorded physics settings."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.agents import Reference
from rtb.core.case import Case, load_case
from rtb.core.pairs import case_for
from rtb.core.references.route import RouteReference
from rtb.core.runner import run_episode
from rtb.fake.plant import KinematicPlant
from rtb.kits import lds03, sts3215
from rtb.robots.crazyflie import plant as crazyflie_plant
from rtb.kits.vl53l8cx import VALID as TOF_VALID
from rtb.mujoco.plant import MujocoPlant

W01 = Path(__file__).parent / "fixtures" / "w01.yaml"
CRAZYFLIE_CALIBRATED = ["rotor drag", "ground effect", "imbalance", "start charge"]
BASIC_CALIBRATED = ("basic", "calibrated")


def physics(case: Case, which: str) -> Case:
    """`case` asking for `which`, validated as a case file saying so would be."""
    return Case.model_validate({**case.model_dump(), "physics": which})


def built(case: Case, seed: int) -> dict:
    """The plant's report of the case's scene for `seed`, built and bound, no robot started."""
    plant = MujocoPlant()
    try:
        plant.build(case, seed)
        return plant.report()
    finally:
        plant.close()


def test_physics_round_trips_and_requires_a_body_for_calibration():
    case = load_case(W01)
    assert case.physics == "basic"
    assert case.model_dump()["physics"] == "basic" and Case.model_validate_json(case.model_dump_json()) == case
    assert physics(case, "basic") == case and physics(case, "basic").model_dump_json() == case.model_dump_json()
    for robot in ("crazyflie", "lekiwi", "microduck", "pupper", "turtlebot3"):
        assert "physics" not in built(case_for(load_case("cases/h1-go.yaml"), robot), 0), robot
    calibrated = physics(case, "calibrated")
    assert calibrated.model_dump()["physics"] == "calibrated" and Case.model_validate(calibrated.model_dump()) == calibrated
    with pytest.raises(ValueError, match="runs on mujoco"):
        Case.model_validate({**case.model_dump(), "engine": "fake", "physics": "calibrated"})
    with pytest.raises(ValueError):
        physics(case, "unknown")


def test_each_seeds_calibrated_crazyflie_is_a_unit_of_its_own_within_the_recorded_fleets_spread():
    """Under calibrated each seed's drone is drawn: its imbalance a share of the arm and of the yaw authority from the 85
    recorded flights' spread, its start charge some of the pack already used; the same seed draws the same drone and
    six seeds six drones. A basic drone has none of it."""
    case = physics(case_for(W01, "crazyflie"), "calibrated")
    drawn = [built(case, seed)["physics"] for seed in range(6)]
    tilt_mm = [crazyflie_plant.ARM * 1000 * p / 100 for p in (min(crazyflie_plant.TILT_SHARES_PCT),
                                                               max(crazyflie_plant.TILT_SHARES_PCT))]
    yaw_mm = crazyflie_plant.THRUST2TORQUE * 1000 * max(crazyflie_plant.YAW_SHARES_PCT) / 100
    for unit in drawn:
        assert unit["calibrated"] == CRAZYFLIE_CALIBRATED
        x, y, yaw = unit["imbalance_mm"]
        assert tilt_mm[0] - 1e-3 <= math.hypot(x, y) <= tilt_mm[1] + 1e-3, unit
        assert abs(yaw) <= yaw_mm + 1e-3, unit
        assert 0.0 <= unit["start_charge_used"] <= crazyflie_plant.START_USED_MAX, unit
    assert len({tuple(u["imbalance_mm"]) for u in drawn}) == 6
    assert len({u["start_charge_used"] for u in drawn}) == 6
    assert built(case, 0)["physics"] == drawn[0]
    assert "physics" not in built(case_for(W01, "crazyflie"), 0)


def _write(servo_id: int, addr: int, data: list[int]) -> bytes:
    """A WRITE packet as LeRobot's host sends it on the bus."""
    body = bytes([servo_id, len(data) + 3, sts3215.WRITE, addr, *data])
    return b"\xff\xff" + body + bytes([sts3215.checksum(body)])


def _held_arm(which: str, p_gain: int) -> tuple[dict[int, int], dict]:
    """LeKiwi held in this process under `which`: each arm servo given `p_gain` and its torque, as LeRobot's host
    configures an SO-101, then 1 s holding where power-up left it. How far each servo's Present_Position is then from
    its goal, in encoder steps (servos 1 to 5 the arm's joints, 6 the jaw), and the plant's report."""
    case = physics(case_for(W01, "lekiwi"), which)
    plant = MujocoPlant()
    try:
        plant.build(case, 0)
        plant.reset(case, 0)
        kit = next(iter(plant.adapters.values()))
        bus = sts3215.Bus(list(kit.servos.values()))
        for sid in range(1, 7):
            bus.feed(_write(sid, sts3215.P_COEFFICIENT, [p_gain]))
            bus.feed(_write(sid, sts3215.TORQUE, [1]))
        plant.step(1.0)
        return ({sid: kit.servos[sid].present()[0] - kit.servos[sid].goal_steps() for sid in range(1, 7)},
                plant.report())
    finally:
        plant.close()


def test_under_calibrated_lekiwis_arm_gives_under_its_own_weight_as_its_servos_p_register_sets(held_lekiwi):
    """basic's arm servo is Menagerie's, about a hundred times as stiff as the real one at LeRobot's P 16: it holds the
    arm to the step whatever P says. calibrated's is BAM's: the elbow and the shoulder sit off their goals under the arm's
    weight, by less at the factory's P 32, which the host can write, as on a real SO-101. The plant's report names
    the change under calibrated alone."""
    (basic, basic_report), (soft, report), (stiff, _) = _held_arm("basic", 16), _held_arm("calibrated", 16), _held_arm("calibrated", 32)
    assert "physics" not in basic_report and report["physics"] == {"calibrated": ["arm servos", "omniwheel traction"]}
    assert all(abs(e) <= 1 for e in basic.values()), basic
    assert abs(soft[3]) >= 10 and abs(soft[2]) >= 3, soft  # 1 step = 1.5 mrad: the elbow about 30 mrad off at P 16
    assert abs(stiff[3]) < abs(soft[3]) and abs(stiff[2]) <= abs(soft[2]), (soft, stiff)
    assert soft[1] == soft[5] == 0, soft  # the base's turn and the wrist's roll carry no weight


def test_a_calibrated_crazyflie_has_the_grounds_lift_over_it_the_right_way_up_and_none_upside_down():
    """The Flow deck of a drone upside down 2 m up looks at the ceiling, if at anything, and its height reads 1 mm:
    that was taken for the floor just below, and its rotors had their whole ground effect, 6.7 %, at any height."""
    from rtb.robots.crazyflie.bench import flight_spec
    from rtb.robots.crazyflie.plant import Readout, Truth
    from rtb.robots.crazyflie.sensing import Rangers
    from rtb.kits.surfaces import Floors

    model = flight_spec().compile()
    data = mujoco.MjData(model)
    root = model.body("cf2").id

    def factor(height_m: float, R: np.ndarray) -> float:
        rng = np.random.default_rng(0)
        data.qpos[2] = height_m
        mujoco.mj_forward(model, data)
        readout = Readout(rng, Rangers(model, data, root, Floors(), rng))
        readout.readings(0, Truth(np.array([0.0, 0.0, height_m]), R, np.zeros(3), np.zeros(3), np.zeros(3)), 0, 4.0, 0.0)
        return crazyflie_plant.ground_factor(readout.h, readout.r22)

    level, flipped = np.eye(3), np.diag([1.0, -1.0, -1.0])
    assert factor(2.0, flipped) == 1.0
    assert factor(0.02, level) > 1.05 and 1.0 < factor(2.0, level) < 1.0001
    # nearly on its side, its deck to a wall 2 m away: that is 2 m, not the 2 cm its upward part comes to
    assert crazyflie_plant.ground_factor(2.0 * 0.01, 0.01) == crazyflie_plant.ground_factor(2.0)


def test_a_calibrated_crazyflie_flies_its_own_drone_and_its_result_says_which():
    """The reference's route for 0.5 s under calibrated, through the takeoff: the drone the plant drew for the seed flies, and
    the result names the physics and that drone. The fake engine also records its body model."""
    case = physics(case_for(W01, "crazyflie").model_copy(update={"limit_s": 0.5}), "calibrated")
    plant = MujocoPlant()
    try:
        r = run_episode(plant, case, 0, RouteReference(), stop_on_success=False)
    finally:
        plant.close()
    assert r["status"] == "ok" and r["physics"] == "calibrated", r
    assert r["plant"]["physics"] == built(case, 0)["physics"]
    basic = run_episode(KinematicPlant(), load_case(W01).model_copy(update={"engine": "fake", "limit_s": 1.0}), 0,
                     Reference())
    assert basic["physics"] == "basic" and "physics" not in basic.get("plant", {})


def _held(case: Case, look):
    """`look(kit)` of the case's robot in its scene for seed 0, built and bound, and the plant's report of it."""
    plant = MujocoPlant()
    try:
        plant.build(case, 0)
        return look(plant.adapters["robot"]), plant.report()
    finally:
        plant.close()


def _ring(head) -> np.ndarray:
    """The LDS-03's first whole ring after the driver's start command, as its packets carry it: mm, 0 for none."""
    head.command(0, lds03.START)
    head.measure(lds03.COMMAND_NS + 101_000_000)
    return np.array(head.ring[1])


def test_under_calibrated_the_burgers_lidar_sees_through_glass_met_askew_and_less_far_on_what_returns_little():
    """The LDS-03's ring under basic and calibrated from the same pose and the same noise. In the office calibrated sees past the glass
    partitions its rays meet askew, which basic takes for walls; in the street's daylight, which its 60,000 lux rating
    covers, it loses far returns from what reflects little or is met at a graze. Neither sees nearer than basic anywhere,
    and the plant reports the change under calibrated alone."""
    for name, passed, lost in (("o1-go", 20, 5), ("s1-go", 0, 20)):
        case = case_for(load_case(f"cases/{name}.yaml"), "turtlebot3")
        (basic, basic_report), (calibrated, report) = (_held(physics(case, which), lambda kit: _ring(kit.lidar)) for which in BASIC_CALIBRATED)
        assert "physics" not in basic_report and report["physics"] == {"calibrated": ["lidar returns"]}
        farther, gone = (calibrated > basic) & (basic > 0), (basic > 0) & (calibrated == 0)
        assert farther.sum() >= passed and gone.sum() >= lost, (name, int(farther.sum()), int(gone.sum()))
        assert np.array_equal(basic[~farther & ~gone], calibrated[~farther & ~gone]), name


def test_under_calibrated_the_microducks_tof_reports_only_what_returns_it_enough_light_and_less_far_in_daylight():
    """At the same pose, calibrated keeps most indoor returns. Outdoors the near pavement
    returns enough light in daylight, while the upper rays meet distant surfaces at a graze.
    """
    frames = {}
    for name in ("h1-go", "s1-go"):
        case = case_for(load_case(f"cases/{name}.yaml"), "microduck")
        for which in BASIC_CALIBRATED:
            frames[name, which], report = _held(physics(case, which), lambda kit: kit.tof.frames(0))
            assert ("physics" in report) == (which == "calibrated"), (name, which)
    (d1, s1), (d2, s2) = frames["h1-go", "basic"], frames["h1-go", "calibrated"]
    both = (s1 == TOF_VALID) & (s2 == TOF_VALID)
    assert both.sum() >= 0.75 * (s1 == TOF_VALID).sum() > 40 and np.median(np.abs(d2 - d1)[both]) < 10.0
    (basic, raw), (calibrated, status) = frames["s1-go", "basic"], frames["s1-go", "calibrated"]
    assert (raw == TOF_VALID).all()
    assert (basic[:8] > 650).all() and not (status[:8] == TOF_VALID).any()
    # Rows 2–7 look down at the pavement. At 129 mm high and about 50 degrees
    # below horizontal the bottom row should hit it about 170 mm away.
    assert (status[16:] == TOF_VALID).all()
    assert abs(np.median(calibrated[-8:]) - 170) < 10
    assert np.median(np.abs(calibrated[16:] - basic[16:])) < 10


def test_a_calibrated_tof_zone_reports_its_strongest_target_a_thin_post_before_a_wall_where_the_basic_median_gives_the_wall():
    """ST's VL53L8CX reports a zone's strongest target (its default target order): a 4 mm post 0.4 m ahead, in a
    column of a zone's rays before a white wall 1.5 m away, returns the zone more light than the wall behind it, so calibrated reports
    the post where basic, the median of the zone's rays, gives the wall. Elsewhere both see the wall, within a tenth, calibrated
    where it returns enough light. In the duck's own scene, at rest."""
    import mujoco

    from rtb.robots.microduck import body as microduck_body
    from rtb.kits.surfaces import Floors
    from rtb.kits.vl53l8cx import RayFrames, ReturnFrames

    def posed(spec):
        m = spec.compile()
        d = mujoco.MjData(m)
        d.qpos[[m.joint(n).qposadr[0] for n in microduck_body.JOINT_NAMES]] = microduck_body.REST_POSITION
        mujoco.mj_forward(m, d)
        return m, d

    microduck_body.model_dir()
    m, d = posed(microduck_body.duck_spec())
    site = m.site("tof").id
    n = RayFrames.ZONES * RayFrames.SUB
    column = RayFrames(m, d, site, np.random.default_rng(0)).local[(n // 2 - 2) * n + n // 2 - 2]  # zone (3, 3)'s middle
    ahead = d.site_xmat[site].reshape(3, 3) @ column
    spec = microduck_body.duck_spec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.004, 0.004, 0.05), rgba=(0.5, 0.5, 0.5, 1),
                            pos=d.site_xpos[site] + 0.4 * ahead)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.005, 4.0, 4.0), rgba=(0.9, 0.9, 0.9, 1),
                            pos=d.site_xpos[site] + np.array([1.5, 0.0, 0.0]))
    m, d = posed(spec)
    (d1, s1), (d2, s2) = (RayFrames(m, d, site, np.random.default_rng(0))(0),
                          ReturnFrames(m, d, site, np.random.default_rng(0), Floors())(0))
    assert (s1 == TOF_VALID).all() and (d1 > 1400).all(), "basic: the wall in every zone"
    post, seen = (s2 == TOF_VALID) & (d2 < 500), s2 == TOF_VALID
    assert 1 <= post.sum() <= 3 and post[3 * 8 + 3], np.flatnonzero(post)
    assert seen.sum() > 40 and (np.abs(d2 - d1) / d1)[seen & ~post].max() < 0.1, "elsewhere both see the wall"


def test_under_calibrated_a_person_walks_on_for_its_reaction_time_before_it_gives_way_to_a_robot_in_its_way():
    """The plant's own movers, a resident walking from the hall to the kitchen with a robot standing on its way. Under
    basic it gives way the step the robot comes within its yield distance, here half a metre; under calibrated it walks on as it
    was for its reaction time first, half a second, up to the mover's least gap of the robot and never past it."""
    from rtb.actors.yielding import MIN_GAP_M, REACTION_S
    from rtb.core.case import MoverSpec

    case = case_for(load_case("cases/h1-go.yaml"), "lekiwi").model_copy(update={"movers": [
        MoverSpec(name="resident", start="hall", schedule=[(0.0, "kitchen")], yield_m=0.5)]})
    dt = 0.02

    def walked(which: str, robot=None) -> list[tuple[float, bool, float, object]]:
        """(t, giving way, the surface gap to the robot, where it is) at each step of 6 s, the robot standing."""
        plant = MujocoPlant()
        try:
            plant.build(physics(case, which), 0)
            (person,) = plant.movers
            out = []
            for k in range(round(6.0 / dt)):
                t = round(k * dt, 6)
                plant.movers.step(t, dt, [(robot, 0.2)] if robot is not None else [])
                gap = float(np.linalg.norm(person.pos[:2] - robot)) - 0.2 - person.radius if robot is not None else 0.0
                out.append((t, person.yielding, gap, person.pos[:2].copy()))
            return out
        finally:
            plant.close()

    robot = walked("basic")[round(3.0 / dt)][3]  # where the resident is 3 s into its walk, with no robot about
    (basic, calibrated) = (walked(which, robot) for which in BASIC_CALIBRATED)
    t1, t2 = (next(t for t, giving, _, _ in run if giving) for run in (basic, calibrated))
    assert abs(t2 - t1 - REACTION_S) <= dt + 1e-9, (t1, t2)
    assert [row[3].tolist() for row in basic if row[0] < t1] == [row[3].tolist() for row in calibrated if row[0] < t1]
    gap_at = {name: next(g for t, _, g, _ in run if t == at) for name, run, at in (("basic", basic, t1), ("calibrated", calibrated, t2))}
    assert gap_at["calibrated"] < gap_at["basic"] - 0.2 and min(g for _, _, g, _ in calibrated) >= MIN_GAP_M - 1e-6, gap_at
