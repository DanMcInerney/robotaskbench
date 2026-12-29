"""What grips, slips and pushes: the friction between two materials, a robot's motors at their limits, and its wheels on
the floor."""

import math
from contextlib import closing, contextmanager
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.case import Case, load_case
from rtb.core.materials import CONTACTS, MATERIALS, TEXTURES, contact_pair
from rtb.kits import sts3215, sts3215_law
from rtb.mujoco.plant import MujocoPlant

MISSIONS = Path(__file__).resolve().parents[1] / "suites" / "standard" / "cases"


@contextmanager
def house(robot: str, spawn: str, **changes):
    """The house with nobody in it, `robot` standing at `spawn`."""
    case = {**load_case("cases/h1-go.yaml").model_dump(), "movers": [],
            "robots": [{"name": robot, "spawn": spawn, "options": {"camera": False}}], **changes}
    with closing(MujocoPlant()) as plant:
        plant.build(Case.model_validate(case), 0)
        yield plant


def bus_of(kit):
    """Writes a servo's register over the kit's own bus: a byte, or a word if `value` is one."""
    bus = sts3215.Bus(list(kit.servos.values()))

    def write(servo: int, address: int, value: int, word: bool = False) -> None:
        body = bytes([servo, 5 if word else 4, sts3215.WRITE, address, *([value & 0xFF, value >> 8] if word else [value])])
        bus.feed(b"\xff\xff" + body + bytes([sts3215.checksum(body)]))

    return bus, write


def pair_of(model, one: str, other: str) -> int:
    ids = {model.geom(one).id, model.geom(other).id}
    (pair,) = [i for i in range(model.npair) if {int(model.pair_geom1[i]), int(model.pair_geom2[i])} == ids]
    return pair


# ---- materials

def test_every_material_is_whole_and_friction_is_the_same_both_ways():
    for a in CONTACTS:
        for b in CONTACTS:
            assert contact_pair(a, b) == contact_pair(b, a), (a, b)
    for name, of in MATERIALS.items():
        assert of.touch in CONTACTS and (of.texture is None or of.texture in TEXTURES), name


def test_a_material_that_does_not_exist_is_refused_by_name():
    with pytest.raises(ValueError, match="no material 'unobtainium'"), \
            house("turtlebot3", "hall", objects=[{"name": "bad", "at": "study", "material": "unobtainium"}]):
        pass


def test_a_things_own_friction_holds_against_a_jaw_that_grips_better():
    rod = {"name": "rod", "at": "dining_arm", "shape": "cylinder", "size": (0.025, 0.08), "mass": 0.08, "friction": 0.14}
    with house("so101", "dining_arm", objects=[rod]) as plant:
        model, data = plant.model, plant.data
        mujoco.mj_forward(model, data)
        jaw, thing = model.geom("robot/fixed_jaw_box1").id, model.geom("object/rod/geom").id
        free = model.jnt_qposadr[model.body("object/rod").jntadr[0]]
        data.qpos[free:free + 3] = data.geom_xpos[jaw] + [0.0, 0.0, 0.002]
        mujoco.mj_forward(model, data)
        touching = [contact.friction[0] for contact in data.contact if {contact.geom1, contact.geom2} == {jaw, thing}]
        assert touching and touching == pytest.approx([0.14] * len(touching), abs=1e-4)


@pytest.mark.parametrize("spot, offset, floor, mu", [
    ("kitchen", (0.0, 0.0), "ceramic_glossy", 0.32), ("hall", (-0.8, 0.0), "wood", 0.42),  # beside the hall's runner
    ("living_rug", (0.0, 0.0), "fabric_rug", 0.68)])
def test_a_shoved_box_slides_as_far_as_each_rooms_floor_lets_it(spot, offset, floor, mu):
    """v^2 / (2 mu g), from 1 m/s."""
    box = {"name": "parcel", "at": spot, "offset": offset, "size": (0.2, 0.2, 0.15), "mass": 1.0, "material": "cardboard"}
    with house("turtlebot3", "study", objects=[box]) as plant:
        model, data, body = plant.model, plant.data, plant.object_bodies["parcel"]
        start = data.xpos[body].copy()
        assert plant.underfoot.made_of(*start[:2]) == floor
        data.qvel[model.jnt_dofadr[model.body_jntadr[body]]] = 1.0
        for _ in range(round(1.2 / model.opt.timestep)):
            plant.underfoot.sync(model, data)
            mujoco.mj_step(model, data)
        assert data.xpos[body][0] - start[0] == pytest.approx(1.0 / (2 * mu * 9.81), rel=0.15)


def test_a_steel_spoon_slides_on_a_worlds_counter_as_steel_on_its_material():
    spoon = {"name": "spoon", "at": "prep_front", "shape": "fork", "material": "steel_smooth", "mass": 0.06}
    with house("so101", "bimanual_mount", objects=[spoon], world=str(MISSIONS.parent / "worlds" / "kitchen_counter.yaml"),
               category=["pickup"], success={"held": {"entity": "spoon"}}, limit_s=10.0) as plant:
        pair = pair_of(plant.model, "place/main_counter/top", "object/spoon/col_handle")
        assert plant.model.pair_friction[pair, 0] < 0.40


# ---- motors

def test_a_servo_obeys_its_torque_registers_folds_back_when_overloaded_and_says_so_on_its_bus():
    """The gripper's, blocked half open: half its PWM across the motor's 2.48 ohm, then its Protective_Torque once it has
    stalled for its Protection_Time, 0.25 s."""
    with house("so101", "dining_arm") as plant:
        kit, data = plant.adapters["robot"], plant.data
        bus, write = bus_of(kit)
        servo, dt = kit.servos[6], kit.control_dt
        for register, value in ((sts3215.P_COEFFICIENT, 16), (sts3215.OVERLOAD_TORQUE, 25), (sts3215.PROTECTION_TIME, 25),
                                (sts3215.PROTECTIVE_TORQUE, 20), (sts3215.MAX_ACCELERATION, 254),
                                (sts3215.ACCELERATION, 254), (sts3215.TORQUE, 1)):
            write(6, register, value)
        write(6, sts3215.MAX_TORQUE_LIMIT, 500, word=True)
        write(6, sts3215.PROTECTION_CURRENT, 250, word=True)
        write(6, sts3215.GOAL_POS, servo.range_max, word=True)
        for _ in range(round(0.05 / dt)):
            kit.arm_servos.sense()
            kit.arm_servos.follow(dt)
            mujoco.mj_step(plant.model, data)
        kit.arm_servos.sense()
        assert abs(servo.present()[1]) > 50  # on its way

        def stall(seconds: float) -> list[float]:
            torques = []
            for _ in range(round(seconds / dt)):
                data.qpos[kit.arm.gq], data.qvel[kit.arm.gd] = 0.6, 0.0
                kit.arm_servos.follow(dt)
                torques.append(abs(data.ctrl[kit.arm.gact]))
            return torques

        write(6, sts3215.GOAL_POS, servo.range_min, word=True)
        assert max(stall(0.16)) == pytest.approx(1.705, abs=0.01)
        assert stall(0.24)[-1] <= 0.70
        kit.arm_servos.sense()
        said = servo.telemetry()
        assert said["status"] & sts3215.ERR_OVERLOAD and said["volts"] == pytest.approx(7.4, abs=0.1) and said["current_a"] > 0.3
        (reply,), _ = bus.feed(b"\xff\xff\x06\x02\x01" + bytes([sts3215.checksum(b"\x06\x02\x01")]))
        assert reply[4] & sts3215.ERR_OVERLOAD


def test_a_sagging_battery_weakens_a_motor_and_leaves_its_goal():
    """40 % by the case's limit, so 20 % halfway there."""
    with house("tests/fixtures/robots/custom_rover", "hall", realism={"battery_sag_pct": 40.0}, limit_s=10.0) as plant:
        motor = plant.model.actuator("robot/steer_fl")
        assert motor.forcelimited[0] and motor.forcerange.tolist() == [-16.0, 16.0]
        plant.data.time = 5.0
        plant.data.ctrl[motor.id] = 0.04
        for _ in range(2):
            plant._realism.before_control(plant.data.time, plant.adapters)
            assert motor.forcerange[1] == pytest.approx(12.8) and plant.data.ctrl[motor.id] == pytest.approx(0.04)
            plant._realism.after_step(plant.data)
            assert motor.forcerange[1] == pytest.approx(12.8)  # as the recorder keeps it


# ---- wheels

@pytest.mark.parametrize("spot, floor, rolling", [("kitchen", "ceramic_glossy", 0.012), ("living_rug", "fabric_rug", 0.075)])
def test_a_floor_slows_a_coasting_lekiwi_by_its_rolling_resistance(held_lekiwi, spot, floor, rolling):
    """Rolling at 0.35 m/s without slip, its wheels' spin counted with its own momentum and the gearboxes' loss taken off."""
    with house("lekiwi", spot) as plant:
        kit, data = plant.adapters["robot"], plant.data
        assert plant.underfoot.made_of(*kit.view.pos()[:2]) == floor
        radius, along = 0.0508, np.array([-1, 0, 1]) * math.sqrt(3) / 2  # the front wheels' share of the way ahead
        inertia = sts3215_law.ARMATURE + 0.5 * 0.05 * radius**2
        lever = plant.model.body_subtreemass[kit.view.root] * radius
        data.qvel[kit.view.dadr] = 0.35
        kit.wheel_speed[:] = along * (0.35 / radius * 4096 / math.tau)

        def spin() -> np.ndarray:
            return kit.wheel_speed * (math.tau / 4096)

        def momentum_per_kg() -> float:
            return data.qvel[kit.view.dadr] + inertia * (along @ spin()) / lever

        start, gearboxes = momentum_per_kg(), 0.0
        for _ in range(80):
            kit.step_body(0.0)
            mujoco.mj_step(plant.model, data)
            gearboxes += kit.control_dt * (along @ (sts3215_law.VISCOUS * spin() + sts3215_law.FRICTION * np.sign(spin()))) / lever
        assert 0 < data.qvel[kit.view.dadr] < 0.35
        assert start - momentum_per_kg() - gearboxes == pytest.approx(rolling * 9.81 * 0.4, abs=0.01)


def test_a_lekiwis_wheels_spin_on_tiles_when_it_starts_at_full_speed(held_lekiwi):
    with house("lekiwi", "kitchen") as plant:
        kit = plant.adapters["robot"]
        _, write = bus_of(kit)
        for sid, ticks in ((7, -1800), (8, 0), (9, 1800)):
            for register, value in ((sts3215.MODE, 1), (sts3215.MAX_ACCELERATION, 254), (sts3215.ACCELERATION, 254),
                                    (sts3215.TORQUE, 1)):
                write(sid, register, value)
            write(sid, sts3215.GOAL_VEL, sts3215.sign_magnitude(ticks, 15), word=True)
        slipped, currents = False, []
        for _ in range(30):
            kit.step_body(0.0)
            mujoco.mj_step(plant.model, plant.data)
            kit.sense_body()
            slipped = slipped or bool(kit.wheel_slipping[0] or kit.wheel_slipping[2])
            currents.append(kit.servos[7].telemetry()["current_a"])
        assert slipped and max(currents) > 0.5 and currents[-1] < max(currents)  # the launch's current, then less


def test_a_burgers_tyres_grip_each_room_as_its_floor_does_scaled_as_the_case_asks():
    with house("turtlebot3", "hall", perturbations={"friction_scale": (0.5, 0.5)}) as plant:
        model, data = plant.model, plant.data
        tyre = next(i for i in range(model.npair) if model.geom("floor").id in (model.pair_geom1[i], model.pair_geom2[i]))
        at = plant.adapters["robot"].view.qadr
        for spot, mu in (("kitchen", 0.55), ("living_rug", 0.92)):
            data.qpos[at:at + 2] = plant.world.spot(spot)[:2]
            mujoco.mj_forward(model, data)
            plant.underfoot.sync(model, data)
            assert model.pair_friction[tyre, 0] == pytest.approx(mu * 0.5, abs=1e-4), spot


@pytest.mark.parametrize("mission, wheels, radius, track", [
    ("task-13-office-blind-lidar-mail.yaml", ("wheel_left", "wheel_right"), 0.033, 0.160),
    ("task-09-house-two-item-tidy.yaml", ("joint_left_wheel", "joint_right_wheel"), 0.0508, 0.3153)])
def test_a_robot_that_turns_on_the_spot_turns_as_far_as_its_wheels(mission, wheels, radius, track):
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(load_case(MISSIONS / mission), 0)
        m, d = plant.model, plant.data
        joints = [m.joint(f"robot/{w}") for w in wheels]
        q, v = [int(j.qposadr[0]) for j in joints], [int(j.dofadr[0]) for j in joints]
        base = int(m.body_parentid[int(joints[0].bodyid[0])])
        plant.underfoot.sync(m, d)
        mujoco.mj_forward(m, d)
        start, was, turned = d.qpos[q].copy(), None, 0.0
        gain = 400 * float(m.body_mass[base]) * radius**2
        for k in range(int(3.0 / m.opt.timestep)):
            heading = math.atan2(d.xmat[base][3], d.xmat[base][0])
            turned, was = turned + math.remainder(heading - (heading if was is None else was), math.tau), heading
            speed = min(1.0, 2 * k * m.opt.timestep) * 0.6 * track / 2 / radius  # 0.6 rad/s, half a second to get there
            d.qfrc_applied[v] = gain * (np.array([-speed, speed]) - d.qvel[v])
            mujoco.mj_step(m, d)
        by_wheels = float(np.diff(d.qpos[q] - start)[0]) * radius / track
        assert by_wheels > 1.2 and turned == pytest.approx(by_wheels, rel=0.03)


def test_a_mug_rides_a_turning_table_where_it_was_put():
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(load_case(MISSIONS / "task-37-turntable-mug-intercept.yaml"), 0)

        def out() -> float:
            return math.dist(plant.data.body("object/blue_mug").xpos[:2], plant.data.body("articulated/lazy_susan").xpos[:2])

        plant.step(2.0)
        before = out()
        plant.step(20.0)
        assert out() - before < 0.0005
