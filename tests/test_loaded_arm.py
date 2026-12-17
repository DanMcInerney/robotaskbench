"""A loaded grasp through send_action, the calibrated register file, contacts and sensor delivery.

The script knows the fixture dimensions. Only the observer reads simulated contact forces or the
payload pose. The free block never has a constraint to the hand. All phases use the same command
stream across loads and integrator settings, including two seconds without any solver commands.
"""

import math
from unittest.mock import patch
from contextlib import closing
from dataclasses import dataclass, replace

import mujoco as mj
import numpy as np
import pytest

from rtb.core.case import Case
from rtb.kits import sts3215 as st
from rtb.kits.so101_arm import GRIP_HI, GRIP_LO
from rtb.mujoco import scene
from rtb.mujoco.plant import MujocoPlant
from rtb.mujoco.robots.arm_ik import ARM, REST
from rtb.places.schema import PlaceDefinition, save_place_world


def bench(tmp_path, robot, mass, material, width, pad):
    # Same work surface relative to the arm mount. LeKiwi stands on its own wheels next to it.
    mobile = robot == "lekiwi"
    h = .126 if mobile else .15
    world = PlaceDefinition(
        name="pinch", size=(2, 2),
        spots={"base": (.93 if mobile else 1., 1., 0 if mobile else h), "pick": (1.20, 1., h)},
        surfaces=[dict(name="stage", pos=(1.30 if mobile else 1.10, 1., h), size=(.36 if mobile else .8, .70, .04))],
    )
    return Case.model_validate(dict(
        id="pinch", engine="mujoco", world=str(save_place_world(world, tmp_path / "bench.yaml")),
        say="Lift the block.", category=["place"], physics="calibrated", seeds={"dev": [0]}, limit_s=15,
        robot=dict(name=robot, spawn="base", options={"camera": False, "jaw_material": pad}),
        realism=dict(profile="lab", shocks=[dict(t_s=6.25 if mobile else 7.60, entity="block",
                                                 force_n=(.25, 0, 0), duration_s=.08)]),
        objects=[dict(name="block", at="pick", shape="box", size=(.04, width, .05),
                      mass=mass, material=material, colour=(.9, .1, .05))],
        success={"held": {"by": "robot", "entity": "block"}},
    ))


@dataclass
class Sample:
    t_s: float
    x_m: float
    z_m: float
    angle_rad: float
    opening_pct: float
    current_a: float
    normal_n: float
    friction_n: float
    upward_n: float
    moment_nm: float
    overloaded: bool


def sample(plant, block, bus):
    m, d, kit = plant.model, plant.data, plant.body()
    # Motor 6 via a native protocol-0 read, including the packet error byte on overload.
    packet = bytes([6, 4, st.READ, st.PRESENT_POS, 15])
    reply, _ = bus.feed(b"\xff\xff" + packet + bytes([st.checksum(packet)]))
    assert len(reply) == 21 and st.checksum(reply[2:-1]) == reply[-1]
    current = int.from_bytes(reply[-3:-1], "little") * .0065
    opening = plant.observe()["state"]["arm_gripper.pos" if kit.name == "lekiwi" else "gripper.pos"]
    force, torque, wrench = np.zeros(3), np.zeros(3), np.zeros(6)
    normal = friction = 0.
    for i, contact in enumerate(d.contact):
        a, b = m.geom_bodyid[contact.geom]
        if block not in (a, b) or (b if a == block else a) not in kit.view.bodies:
            continue
        mj.mj_contactForce(m, d, i, wrench)
        frame = contact.frame.reshape(3, 3).T * (1 if b == block else -1)
        f = frame @ wrench[:3]
        force += f
        torque += frame @ wrench[3:] + np.cross(contact.pos - d.xipos[block], f)
        normal += wrench[0]
        friction += contact.friction[0] * wrench[0]
    x, _, z = d.xpos[block]
    angle = 2 * math.acos(min(1., abs(d.xquat[block, 0])))
    return Sample(round(d.time, 4), x, z, angle, opening, current, normal, friction, force[2],
                  np.linalg.norm(torque), bool(reply[4] & st.ERR_OVERLOAD))


def carry(plant, width, observe):
    kit, d = plant.body(), plant.data
    arm = kit.arm
    q = np.r_[d.qpos[arm.jq], d.qpos[arm.gq]]
    base = d.xpos[arm.arm_body].copy()
    prefix = "arm_" if kit.name == "lekiwi" else ""

    def at(x, z):
        # Offline plan for the *unloaded* arm. Approximate compliance from the original
        # bench calibration, held fixed across models. No reaction or payload feedback.
        target = base + [x, .0325 - width / 2, z]
        angles = arm.solve(target, math.pi / 2, REST, either_way=False)
        assert angles is not None, target
        arm.ik.qpos[arm.jq] = angles
        mj.mj_forward(plant.model, arm.ik)
        return angles + arm.ik.qfrc_bias[arm.jd] / 8.9

    def move(phase, goal, seconds, wait=.36):
        nonlocal q
        n = round(seconds / .04)
        for i in range(n + round(wait / .04)):
            if i < n:
                f = (i + 1) / n
                pos = q + (goal - q) * f**2 * (3 - 2*f)
                cmd = {prefix + name + ".pos": float(np.degrees(v)) for name, v in zip(ARM, pos)}
                cmd[prefix + "gripper.pos"] = float((pos[-1] - GRIP_LO) * 100 / (GRIP_HI - GRIP_LO))
                if prefix:
                    cmd.update({"x.vel": 0., "y.vel": 0., "theta.vel": 0.})
                ack = plant.command({"verb": "send_action", **cmd})
                assert ack["ok"], (d.time, ack)
            # Keep commands at 25 Hz. During the pause, observe foldback and contact
            # loss at the 200 Hz servo cadence, even with a finer physics step.
            samples = 8 if phase == "hold" else 1
            for _ in range(samples):
                plant.step(.04 / samples)
                observe(phase)
        q = goal

    if not prefix:
        unfolded = q.copy()
        unfolded[2] = REST[2]
        move("unfold", unfolded, 1.)
    move("rest", np.r_[REST, .8], 1.)
    move("approach", np.r_[at(.2, .10), .8], 1.)
    grasp = at(.20, .032)
    move("down", np.r_[grasp, .8], .84)
    move("close", np.r_[grasp, -.12], .52, .16)
    move("lift", np.r_[at(.2, .12), -.12], .64, .08)
    move("extend", np.r_[at(.27, .12), -.12], .56, .04)
    move("hold", q, 0, 2.)
    move("release", np.r_[q[:-1], .8], .56, .60)


def trace(tmp_path, robot, mass, material, *, width=.036, pad="pla_plastic", fine=False, offset=0.,
          limit_s=15, sag=0.):
    case = bench(tmp_path, robot, mass, material, width, pad)
    case.limit_s = limit_s
    if sag:
        case.realism.battery_sag_pct = sag
    with closing(MujocoPlant(direct_dev=True)) as p:
        if offset:
            # Two uniform 20 mm halves with unequal densities. Integrate each half about
            # the common centre before compilation, leaving the single collision box intact.
            def asymmetric(*args, **kwargs):
                build = scene.assemble(*args, **kwargs)
                box = build.spec.body("object/block")
                box.explicitinertial = True
                box.mass, box.ipos = mass, [offset, 0, 0]
                xx, yy, zz = .04**2 / 12 - offset**2, width**2 / 12, .05**2 / 12
                box.inertia = mass * np.array([yy + zz, xx + zz, xx + yy])

                return build.spec.compile(), build.movers, build.adapters

            # Do not let a test-only mass distribution enter the production model cache.
            with patch("rtb.mujoco.plant.compile_scene", asymmetric):
                p.reset(case, 0)
        else:
            p.reset(case, 0)
        block = p.model.body("object/block").id
        assert p.model.body_ipos[block, 0] == pytest.approx(offset)
        if fine:
            opt = p.model.opt
            opt.timestep /= 2
            opt.iterations *= 2
            opt.tolerance = 1e-12
            # Halve only the contact integration step. Preserve the original 200 Hz servo clock.
            p.body().step_divider = 2
            p.schedule = replace(p.schedule, dt_base_s=opt.timestep, dividers={"robot": 2})
        bus = st.Bus(list(p.body().servos.values()))
        samples = {}

        def record(phase):
            samples.setdefault(phase, []).append(sample(p, block, bus))

        carry(p, width, record)
        assert len(p.report()["realism_engine"]["shocks_fired"]) == 1
        return samples


@pytest.mark.parametrize("kit_name", ["so101", "lekiwi"])
@pytest.mark.parametrize("fine", [False, True])
def test_loaded_arm_carries_wood_then_releases(tmp_path, kit_name, fine):
    phases = trace(tmp_path, kit_name, .055, "wood", fine=fine)
    z0 = phases["approach"][-1].z_m
    assert phases["close"][-1].current_a > 1.
    assert phases["lift"][-1].z_m > z0 + .060
    for s in phases["hold"]:
        assert s.z_m > z0 + .060 and s.x_m > 1.24 and s.normal_n > 0, s
    held, released = phases["hold"][-1], phases["release"][-1]
    assert held.overloaded and held.current_a < phases["close"][-1].current_a
    assert held.friction_n > .055 * 9.81
    assert held.upward_n == pytest.approx(.055 * 9.81, abs=.05), held
    assert held.moment_nm < .003 and held.angle_rad < math.pi / 4, held
    assert abs(held.angle_rad - phases["hold"][0].angle_rad) < math.radians(2), held
    assert released.opening_pct > held.opening_pct + 15 and released.normal_n == 0, released
    assert released.z_m <= z0 + .003, released


def test_loaded_arm_slips_after_foldback_and_material_changes_the_outcome(tmp_path):
    # 40 x 36 x 50 mm of stainless steel weighs ~560 g. Both grasps lift before foldback.
    drops = []
    for fine in (False, True):
        phases = trace(tmp_path, "so101", .56, "steel_smooth", fine=fine)
        z0 = phases["approach"][-1].z_m
        hold = phases["hold"]
        assert hold[0].z_m > z0 + .035 and hold[0].friction_n > .56 * 9.81, hold[0]
        assert any(s.overloaded and 0 < s.friction_n < .56 * 9.81 for s in hold), hold
        landing = next((s for s in hold if s.z_m < z0 + .004 and s.normal_n == 0), None)
        assert landing is not None, hold[-1]
        drops.append(landing.t_s)
    assert abs(drops[0] - drops[1]) < .04, drops
    rubber = trace(tmp_path, "so101", .56, "steel_smooth", pad="rubber_grip")
    for s in rubber["hold"]:
        assert s.z_m > rubber["approach"][-1].z_m + .025, s


def test_deadline_does_not_change_a_grasp_but_an_explicit_supply_fault_does(tmp_path):
    def steel(**settings):
        return trace(tmp_path, "so101", .56, "steel_smooth", **settings)

    nominal = steel()
    assert steel(limit_s=150) == nominal
    # Preserve the original lab fixture's supply curve as an explicit test.
    low = steel(sag=1.6)
    assert low["lift"][-1].z_m > low["approach"][-1].z_m + .035
    assert low["hold"][-1].normal_n == 0
    assert low["hold"] != nominal["hold"]


def test_jaw_leverage_and_an_off_centre_load(tmp_path):
    narrow, wide, asymmetric = [
        trace(tmp_path, "so101", .055, "wood", **cfg)
        for cfg in ({}, {"width": .046}, {"offset": .007})
    ]
    # Same current and pad, different contact point on the rotating jaw.
    a, b = (trial["lift"][-1] for trial in (narrow, wide))
    assert b.opening_pct > a.opening_pct + 5, b
    assert abs(a.current_a - b.current_a) < .02, b
    assert abs(b.normal_n - a.normal_n) > .1 * a.normal_n, (a, b)
    # Account for both the lever arms and any contact couples about the displaced mass centre.
    held = asymmetric["hold"][-1]
    assert held.z_m > asymmetric["down"][-1].z_m + .06, held
    assert held.upward_n == pytest.approx(.055 * 9.81, abs=.05), held
    assert held.moment_nm < .0005, held  # offset alone would give ~0.0038 N m


def test_recorder_keeps_first_overload_and_tail_without_moving_the_block(tmp_path):
    from rtb.record.capture import read_physics_dump

    case = bench(tmp_path, "so101", .56, "steel_smooth", .036, "pla_plastic")
    with closing(MujocoPlant(direct_dev=True, record_dir=tmp_path)) as plant:
        plant.reset(case, 0)
        block = plant.model.body("object/block").id
        heights = []
        carry(plant, .036, lambda phase: heights.append(float(plant.data.xpos[block, 2])))
        plant.step(9.)
        assert plant.data.time > 19
        plant.save(tmp_path)
    frames = read_physics_dump(tmp_path / "world/physics.bin")
    assert len(frames) <= 221 and frames[-1]["t"] > 19
    trigger, = [f for f in frames if "trigger" in f]
    assert 7.7 <= trigger["t"] <= 7.85 and trigger["trigger"]["kind"] == "overload", trigger["trigger"]
    jaw = trigger["actuators"][trigger["trigger"]["actuator"]]
    assert "sat" not in jaw and jaw["overload"] and jaw["volts"] == pytest.approx(7.4), jaw
    assert any(f["t"] < trigger["t"] for f in frames)
    original = trace(tmp_path, "so101", .56, "steel_smooth")
    expected = [s.z_m for phase in original.values() for s in phase]
    assert heights == pytest.approx(expected, abs=1e-7)
    onset = next(s.t_s for s in original["hold"] if s.overloaded)
    assert abs(onset - trigger["t"]) <= .05
