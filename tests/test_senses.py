"""What a robot's servos, laser and distance sensor report, and how a person makes way for it."""

from __future__ import annotations

from collections import deque
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from rtb.core.case import Case, load_case
from rtb.core.pairs import case_for
from rtb.kits import rplidar_a1, sts3215, ublox
from rtb.kits.vl53l8cx import VALID as TOF_VALID
from rtb.mujoco.plant import MujocoPlant

W01 = Path(__file__).parent / "fixtures" / "w01.yaml"


def _write(servo_id: int, addr: int, data: list[int]) -> bytes:
    """A WRITE as LeRobot's host sends it."""
    body = bytes([servo_id, len(data) + 3, sts3215.WRITE, addr, *data])
    return b"\xff\xff" + body + bytes([sts3215.checksum(body)])


def _held_arm(p_gain: int) -> dict[int, int]:
    """LeKiwi with each arm servo given `p_gain` and its torque, after 1 s holding where power-up left it: how far
    each is from its goal, in encoder steps (servos 1 to 5 the arm's joints, 6 the jaw)."""
    case = case_for(W01, "lekiwi")
    with closing(MujocoPlant()) as plant:
        plant.build(case, 0)
        plant.reset(case, 0)
        kit = next(iter(plant.adapters.values()))
        bus = sts3215.Bus(list(kit.servos.values()))
        for sid in range(1, 7):
            bus.feed(_write(sid, sts3215.P_COEFFICIENT, [p_gain]))
            bus.feed(_write(sid, sts3215.TORQUE, [1]))
        plant.step(1.0)
        return {sid: kit.servos[sid].present()[0] - kit.servos[sid].goal_steps() for sid in range(1, 7)}


def test_lekiwis_arm_gives_under_its_own_weight_as_its_servos_p_register_sets(held_lekiwi):
    """Less at the factory's P 32, which the host can write, as on a real SO-101."""
    soft, stiff = _held_arm(16), _held_arm(32)
    assert abs(soft[3]) >= 10 and abs(soft[2]) >= 3, soft  # 1 step = 1.5 mrad: the elbow about 30 mrad off at P 16
    assert abs(stiff[3]) < abs(soft[3]) and abs(stiff[2]) <= abs(soft[2]), (soft, stiff)
    assert soft[1] == soft[5] == 0, soft  # the base's turn and the wrist's roll carry no weight


def _seen(case: Case, look):
    """`look(kit)` of the case's robot in its scene for seed 0."""
    with closing(MujocoPlant()) as plant:
        plant.build(case, 0)
        return look(plant.adapters["robot"])


def test_the_burgers_lidar_sees_through_glass_met_askew_and_less_far_on_what_returns_little():
    """Against the first thing each ray meets: in the office it sees past glass met askew, and in the street's
    daylight it loses far returns from what reflects little or is met at a graze. It never sees nearer."""
    angles = np.radians(np.arange(360.0))

    def both(kit) -> tuple[np.ndarray, np.ndarray]:
        cast = kit.lidar.cast
        ahead = np.stack([np.cos(-angles), np.sin(-angles), np.zeros(360)], axis=1)
        ahead = ahead @ cast.data.site_xmat[cast.site].reshape(3, 3).T
        first, geom = np.empty(360), np.empty(360, np.int32)
        mujoco.mj_multiRay(kit.model, kit.data, cast.data.site_xpos[cast.site].copy(), ahead.ravel(), None, 1,
                           kit.base_id, geom, first, None, 360, 12.0)
        seen = cast(angles)
        return np.where((geom >= 0) & (first <= 12.0), first, np.inf), np.where(seen <= 12.0, seen, np.inf)

    for name, passed, lost in (("o1-go", 20, 5), ("s1-go", 0, 20)):
        first, seen = _seen(case_for(load_case(f"cases/{name}.yaml"), "turtlebot3"), both)
        farther, gone = np.isfinite(seen) & (seen > first + 1e-6), np.isfinite(first) & np.isinf(seen)
        assert farther.sum() >= passed and gone.sum() >= lost, (name, int(farther.sum()), int(gone.sum()))
        rest = ~farther & ~gone
        assert np.allclose(first[rest], seen[rest]), name  # inf where neither meets anything


def test_the_microducks_tof_sees_a_room_and_in_daylight_only_the_pavement_before_it():
    """Outdoors the near pavement returns enough light, while the upper rays meet distant surfaces at a graze."""
    room = case_for(load_case("cases/h1-go.yaml"), "microduck")
    _, status = _seen(room, lambda kit: kit.tof.frames())
    assert (status == TOF_VALID).sum() > 40
    street = case_for(load_case("cases/s1-go.yaml"), "microduck")  # along the pavement, with nothing ahead
    street = street.model_copy(update={"robot": street.robot.model_copy(update={"spawn": "s_bakery", "yaw": 0.0})})
    mm, status = _seen(street, lambda kit: kit.tof.frames())
    assert not (status[:8] == TOF_VALID).any() and (status[16:] == TOF_VALID).all()
    # At 129 mm high and about 50 degrees below horizontal the bottom row should hit the pavement about 170 mm away.
    assert abs(np.median(mm[-8:]) - 170) < 10


def test_a_tof_zone_reports_its_strongest_target_a_thin_post_before_a_wall():
    """ST's default target order: a 4 mm post 0.4 m ahead returns its zone more light than the white wall 1.5 m away."""
    from rtb.kits.surfaces import Floors
    from rtb.kits.vl53l8cx import RayFrames
    from rtb.robots.microduck import body as microduck_body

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
    middle = (n // 2 - 2) * n + n // 2 - 2  # of zone (3, 3)
    column = RayFrames(m, d, site, np.random.default_rng(0), Floors()).local[middle]
    ahead = d.site_xmat[site].reshape(3, 3) @ column
    spec = microduck_body.duck_spec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.004, 0.004, 0.05), rgba=(0.5, 0.5, 0.5, 1),
                            pos=d.site_xpos[site] + 0.4 * ahead)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.005, 4.0, 4.0), rgba=(0.9, 0.9, 0.9, 1),
                            pos=d.site_xpos[site] + np.array([1.5, 0.0, 0.0]))
    m, d = posed(spec)
    mm, status = RayFrames(m, d, site, np.random.default_rng(0), Floors())()
    seen = status == TOF_VALID
    post = seen & (mm < 500)
    assert 1 <= post.sum() <= 3 and post[3 * 8 + 3], np.flatnonzero(post)
    assert seen.sum() > 40 and (mm[seen & ~post] > 1350).all(), "elsewhere the wall"


def test_a_gnss_receiver_answers_at_once_while_a_fix_is_on_its_way():
    """A fix takes 80 ms to reach the driver. What the driver asks meanwhile is answered first, as a receiver does."""
    ms, fixes = 1_000_000, deque()
    port = ublox.Port(SimpleNamespace(take=lambda: fixes.popleft() if fixes else None))
    port.command(0, ublox.message((0x06, 0x01), b"\x01\x07\x01"))  # send each fix
    assert len(port.due(ms)) == 1
    receiver = ublox.ZedF9P("rtk", SimpleNamespace(put=fixes.append), lambda antenna: 0.0, np.random.default_rng(0))
    receiver.measure(200 * ms, np.zeros(3), np.zeros(3))
    assert port.next_ns() == 280 * ms
    port.command(210 * ms, ublox.message((0x0A, 0x04), b""))
    assert 210 * ms < port.next_ns() < 212 * ms
    assert [data[2:4] for _, data in port.due(212 * ms)] == [b"\x0a\x04"]
    assert [(at, data[2:4]) for at, data in port.due(300 * ms)] == [(280 * ms, b"\x01\x07")]


def test_a_lidar_told_to_stop_sends_no_more_samples_whatever_they_begin_with():
    """A capsule of samples begins with 0xA and 4 bits of its checksum, so it may begin as an answer does (0xA5)."""
    capsules = (rplidar_a1.capsule(0, False, [mm] + [1000] * 95, 1000) for mm in range(1000, 1100))
    data, records = next(c for c in capsules if c[0] == 0xA5), deque()
    port = rplidar_a1.Port(SimpleNamespace(take=lambda: records.popleft() if records else None),
                           SimpleNamespace(put=lambda order: True))
    port.command(0, b"\xa5\x82\x05\x02\x00\x00\x00\x00\x20")  # scan
    records += [rplidar_a1.STAMP.pack(at) + data for at in (10**8, 10**9)]
    assert [len(sent) for _, sent in port.due(10**8)] == [7, len(data)], "the answer, then the samples"
    assert port.next_ns() == 10**9
    port.command(2 * 10**8, b"\xa5\x25")  # stop
    assert port.next_ns() is None


def test_a_person_walks_on_for_its_reaction_time_before_it_gives_way_to_a_robot_in_its_way():
    """The robot stands where the resident comes by 3 s into its walk."""
    from rtb.actors.yielding import MIN_GAP_M, REACTION_S
    from rtb.core.case import MoverSpec

    case = case_for(load_case("cases/h1-go.yaml"), "lekiwi").model_copy(update={"movers": [
        MoverSpec(name="resident", start="hall", schedule=[(0.0, "kitchen")], yield_m=0.5)]})
    dt = 0.02

    def walked(robot=None) -> list[tuple[float, bool, float, object]]:
        """(t, giving way, the gap to the robot, where it is) at each step of 6 s."""
        with closing(MujocoPlant()) as plant:
            plant.build(case, 0)
            (person,) = plant.movers
            out = []
            for k in range(round(6.0 / dt)):
                t = round(k * dt, 6)
                plant.movers.step(t, dt, [(robot, 0.2)] if robot is not None else [])
                gap = float(np.linalg.norm(person.pos[:2] - robot)) - 0.2 - person.radius if robot is not None else 0.0
                out.append((t, person.yielding, gap, person.pos[:2].copy()))
            return out

    robot = walked()[round(3.0 / dt)][3]
    run = walked(robot)
    near, gives = next(t for t, _, gap, _ in run if gap <= 0.5), next(t for t, giving, _, _ in run if giving)
    assert abs(gives - near - REACTION_S) <= 2 * dt + 1e-9, (near, gives)
    assert next(gap for t, _, gap, _ in run if t == gives) < 0.3 and min(gap for _, _, gap, _ in run) >= MIN_GAP_M - 1e-6
