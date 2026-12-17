"""End-to-end physics, tribology, motor-limit, wheel-traction, and resource-usage tests.

Verifies that robots' motors, gripper materials, wheel rollers/tires, and floor/surface materials
genuinely drive MuJoCo contact and actuator dynamics under `physics: calibrated` and check runtime overhead against `physics: basic`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.case import Case, ObjectSpec, Realism, load_case
from rtb.core.materials import (
    MATERIALS,
    contact_pair,
    is_valid_material,
    resolve_material,
    rolling_resistance,
)
from rtb.core.pairs import case_for
from rtb.core.perturbations import Perturbations
from rtb.kits import sts3215, sts3215_law
from rtb.kits.surfaces import FLOORS as SURFACE_TEXTURES
from rtb.mujoco import model_cache
from rtb.mujoco.plant import MujocoPlant
from rtb.places.pbr_materials import MATERIAL_PRESETS

W01 = Path(__file__).parent / "fixtures" / "w01.yaml"
SUITES_WORLDS = Path(__file__).resolve().parents[1] / "suites" / "standard" / "worlds"


def _write_pkt(servo_id: int, addr: int, data: list[int]) -> bytes:
    body = bytes([servo_id, len(data) + 3, sts3215.WRITE, addr, *data])
    return b"\xff\xff" + body + bytes([sts3215.checksum(body)])


def _case_with(base: Case, **updates) -> Case:
    return Case.model_validate({**base.model_dump(), **updates})


# ---------------------------------------------------------------------------- 1. Material library & coverage


def test_material_library_symmetry_ordering_and_full_pbr_coverage():
    """Every PBR preset and layout floor texture resolves cleanly; pairwise matrix is symmetric and physical."""
    names = sorted(MATERIALS)
    for a in names:
        for b in names:
            assert contact_pair(a, b) == contact_pair(b, a), (a, b)

    # Every one of the 48 curated Place PBR presets and all layout floor textures resolves to a valid material
    for preset in MATERIAL_PRESETS:
        assert is_valid_material(preset), f"unmapped PBR preset: {preset}"
        assert resolve_material(preset) in MATERIALS
    for tex in SURFACE_TEXTURES:
        assert is_valid_material(tex), f"unmapped surface texture: {tex}"
        assert resolve_material(tex) in MATERIALS

    # Core physical ordering: 3D-printed PLA vs smooth steel cutlery << rubber pads vs smooth steel
    pla_steel = contact_pair("pla_plastic", "steel_smooth")
    rub_steel = contact_pair("rubber_grip", "steel_smooth")
    assert pla_steel.mu_slide <= 0.20
    assert rub_steel.mu_slide >= 0.60
    assert rub_steel.mu_slide >= 3.5 * pla_steel.mu_slide
    assert rub_steel.mu_torsion >= 5.0 * pla_steel.mu_torsion

    # Wheel traction ordering: slick tile < wood < rough concrete/asphalt
    assert contact_pair("omni_roller", "ceramic_glossy").mu_slide < contact_pair("omni_roller", "wood").mu_slide
    assert contact_pair("omni_roller", "wood").mu_slide < contact_pair("omni_roller", "concrete_asphalt").mu_slide
    assert contact_pair("rubber_tire", "ceramic_glossy").mu_slide < contact_pair("rubber_tire", "concrete_asphalt").mu_slide

    # Rolling resistance: plush area rug >> smooth tile
    assert rolling_resistance("omni_roller", "fabric_rug") >= 4.0 * rolling_resistance("omni_roller", "ceramic_glossy")
    assert rolling_resistance("rubber_tire", "fabric_rug") >= 3.0 * rolling_resistance("rubber_tire", "ceramic_glossy")


def test_cutlery_shape_material_validation_and_basic_defaults():
    """`cutlery` builds cleanly, defaults to smooth steel, and unset `material` stays omitted from basic dumps."""
    plain = ObjectSpec(name="box", at="hall", size=(0.1, 0.1, 0.1))
    assert "material" not in plain.model_dump()

    fork = ObjectSpec(name="dinner_fork", at="dining_arm", shape="cutlery", size=(0.012, 0.11, 0.06), mass=0.065)
    sx, sy, sz = fork.extent()
    assert sx == pytest.approx(0.17)
    assert 0.020 <= sy <= 0.032
    assert sz == pytest.approx(0.012)
    assert fork.rest_z() == pytest.approx(0.006)

    with pytest.raises(ValueError, match="unknown material"):
        ObjectSpec(name="bad", at="hall", material="unobtainium")

    # basic case without explicit material has 0 pairs
    p1 = MujocoPlant()
    try:
        p1.build(load_case("cases/h1-carry.yaml"), 0)
        assert p1.model.npair == 0
    finally:
        p1.close()


# ---------------------------------------------------------------------------- 2. Priority bug fix & PLA vs Rubber grip


def test_explicit_object_friction_overrides_priority1_so101_jaws():
    """Regression: explicit low `ObjectSpec.friction` must beat SO-101's `priority=1` jaw geoms (not tie -> max=1.0)."""
    base = load_case("cases/h1-go.yaml")
    slick = ObjectSpec(name="slick_rod", at="dining_arm", shape="cylinder", size=(0.025, 0.08), mass=0.08, friction=0.14)
    case = _case_with(
        base,
        robots=[{"name": "so101", "spawn": "dining_arm", "options": {"camera": False}}],
        objects=[slick.model_dump()],
    )
    plant = MujocoPlant()
    try:
        plant.build(case, 0)
        m, d = plant.model, plant.data
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object/slick_rod/geom")
        assert int(m.geom_priority[gid]) == 2
        assert float(m.geom_friction[gid, 0]) == pytest.approx(0.14)
        # Position the slick rod right between SO-101's fixed jaw box1 to verify real MuJoCo contact friction
        jaw_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "robot/fixed_jaw_box1")
        bid = m.body("object/slick_rod").id
        qadr = int(m.jnt_qposadr[m.body_jntadr[bid]])
        mujoco.mj_forward(m, d)
        d.qpos[qadr : qadr + 3] = d.geom_xpos[jaw_gid] + np.array([0.0, 0.0, 0.002])
        mujoco.mj_forward(m, d)
        jaw_contacts = [
            float(d.contact[i].friction[0])
            for i in range(d.ncon)
            if {int(d.contact[i].geom1), int(d.contact[i].geom2)} == {gid, jaw_gid}
        ]
        assert jaw_contacts, "expected live contact between slick rod and SO-101 jaw"
        assert all(mu == pytest.approx(0.14, abs=1e-4) for mu in jaw_contacts), jaw_contacts
    finally:
        plant.close()


def test_pla_plastic_jaws_slip_more_than_rubber_jaws_on_smooth_metal_cutlery():
    """Live MuJoCo physics: pinching a smooth steel round-handled fork with PLA jaws vs rubber jaws under pull load."""

    def run_pinch_pull(jaw_material: str) -> tuple[float, float]:
        # Build a standalone precision pinch rig using RTB's actual pairwise tribology parameters
        # AND verify the exact same pair parameters are compiled into full SO-101 scenes!
        base = load_case("cases/h1-go.yaml")
        fork = ObjectSpec(name="fork", at="dining_arm", shape="cutlery", size=(0.012, 0.11, 0.06), mass=0.065)
        case = _case_with(
            base,
            physics="calibrated",
            robots=[{"name": "so101", "spawn": "dining_arm", "options": {"camera": False, "jaw_material": jaw_material}}],
            objects=[fork.model_dump()],
        )
        plant = MujocoPlant()
        try:
            plant.build(case, 0)
            m = plant.model
            h_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object/fork/handle")
            j_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "robot/fixed_jaw_box1")
            pair_mu = None
            pair_params = None
            for pid in range(m.npair):
                if {int(m.pair_geom1[pid]), int(m.pair_geom2[pid])} == {h_gid, j_gid}:
                    pair_mu = float(m.pair_friction[pid, 0])
                    pair_params = (m.pair_friction[pid].copy(), m.pair_solref[pid].copy(), m.pair_solimp[pid].copy())
                    break
            assert pair_mu is not None and pair_params is not None
        finally:
            plant.close()

        # Controlled symmetric 2-jaw pinch + axial pull test using the exact compiled pair friction/solref/solimp
        f5, sr, si = pair_params
        spec = mujoco.MjSpec()
        spec.option.timestep = 0.002
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.noslip_iterations = 3
        spec.option.gravity = [0.0, 0.0, -9.81]
        # Two opposing parallel jaws pinching along Y with identical 3.5 N normal clamp force
        for side, sgn in (("l", 1.0), ("r", -1.0)):
            jb = spec.worldbody.add_body(name=f"jaw_{side}", pos=[0.0, sgn * 0.015, 0.20])
            jb.add_joint(name=f"slide_{side}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, -sgn, 0.0], damping=2.0)
            jb.add_geom(name=f"jaw_{side}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.004, 0.010], mass=0.05)
            act = spec.add_actuator(name=f"pinch_{side}", target=f"slide_{side}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.set_to_motor()
        # Smooth steel round-handled cutlery (12 mm diameter handle + off-center flat head, 65 g)
        fb = spec.worldbody.add_body(name="cutlery", pos=[0.0, 0.0, 0.20])
        fb.add_freejoint()
        q_x = [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]
        fb.add_geom(name="handle", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.006, 0.049, 0.0],
                    pos=[-0.030, 0.0, 0.0], quat=q_x, mass=0.036, condim=6)
        fb.add_geom(name="head", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.030, 0.012, 0.002],
                    pos=[0.055, 0.0, 0.0], mass=0.029, condim=6)
        for side in ("l", "r"):
            p = spec.add_pair(geomname1=f"jaw_{side}", geomname2="handle")
            p.condim = 6
            p.friction = list(f5)
            p.solref = list(sr)
            p.solimp = list(si)
        m2 = spec.compile()
        d2 = mujoco.MjData(m2)
        cbid = m2.body("cutlery").id
        # 1) Clamp gently (3.5 N per jaw) and settle for 0.15 s
        d2.ctrl[:] = 3.5
        for _ in range(75):
            mujoco.mj_step(m2, d2)
        z_start = float(d2.xpos[cbid][2])
        # 2) Apply a 2.0 N downward pull (above PLA max 2*0.17*3.5=1.19 N, well below rubber max 2*0.68*3.5=4.76 N)
        d2.xfrc_applied[cbid, 2] = -2.0
        for _ in range(150):  # 0.30 s
            mujoco.mj_step(m2, d2)
        drop_m = z_start - float(d2.xpos[cbid][2])
        return pair_mu, drop_m

    pla_mu, pla_drop = run_pinch_pull("pla_plastic")
    rub_mu, rub_drop = run_pinch_pull("rubber_grip")
    assert pla_mu == pytest.approx(0.17, abs=1e-4)
    assert rub_mu == pytest.approx(0.68, abs=1e-4)
    assert pla_drop > 0.15, f"expected cutlery to slip out of PLA jaws, dropped only {pla_drop:.4f} m"
    assert rub_drop < 0.01, f"expected rubber jaws to hold cutlery firmly, dropped {rub_drop:.4f} m"


# ---------------------------------------------------------------------------- 3. Spatial floor & Place friction


def test_spatial_floor_friction_changes_object_sliding_across_house_rooms():
    """A shoved cardboard box slides farthest on kitchen ceramic tile, mid on hall wood, shortest on living rug."""
    base = load_case("cases/h1-go.yaml")

    def slide_at(spot: str, offset: tuple[float, float]) -> tuple[str, float]:
        box = ObjectSpec(name="parcel", at=spot, offset=offset, size=(0.2, 0.2, 0.15), mass=1.0, material="cardboard")
        case = _case_with(
            base,
            physics="calibrated",
            movers=[],
            robots=[{"name": "turtlebot3", "spawn": "study", "options": {"camera": False}}],
            objects=[box.model_dump()],
        )
        plant = MujocoPlant()
        try:
            plant.build(case, 0)
            m, d = plant.model, plant.data
            bid = plant.object_bodies["parcel"]
            p0 = d.xpos[bid].copy()
            surf = plant.surface_friction.surface_at(float(p0[0]), float(p0[1]))
            dof = int(m.jnt_dofadr[m.body_jntadr[bid]])
            d.qvel[dof] = 1.0  # 1 m/s shove along +x
            for _ in range(round(1.2 / m.opt.timestep)):
                plant.surface_friction.sync(m, d)
                mujoco.mj_step(m, d)
            dist = float(d.xpos[bid][0] - p0[0])
            return surf, dist
        finally:
            plant.close()

    surf_tile, d_tile = slide_at("kitchen", (0.0, 0.0))       # kitchen ceramic tile
    surf_wood, d_wood = slide_at("hall", (-0.8, 0.0))         # hall bare laminate (off the hall runner)
    surf_rug, d_rug = slide_at("living_rug", (0.0, 0.0))      # living room woven rug

    assert (surf_tile, surf_wood, surf_rug) == ("ceramic_glossy", "wood", "fabric_rug")
    # Exact analytical v^2 / (2 mu g): tile (mu=0.32)->0.159 m, wood (mu=0.42)->0.121 m, rug (mu=0.68)->0.075 m
    assert d_tile > d_wood > d_rug
    assert d_tile == pytest.approx(1.0 / (2 * 0.32 * 9.81), rel=0.15)
    assert d_wood == pytest.approx(1.0 / (2 * 0.42 * 9.81), rel=0.15)
    assert d_rug == pytest.approx(1.0 / (2 * 0.68 * 9.81), rel=0.15)


def test_place_worlds_compile_pbr_materials_into_physical_friction_with_zero_extra_geoms():
    """Place worlds (`kitchen_counter`, `workshop_bench`) compile PBR materials into real pairwise friction."""
    kc_path = SUITES_WORLDS / "kitchen_counter.yaml"
    wb_path = SUITES_WORLDS / "workshop_bench.yaml"
    assert kc_path.is_file() and wb_path.is_file()

    base = load_case("cases/h1-go.yaml")
    fork = ObjectSpec(name="spoon", at="prep_front", shape="cutlery", size=(0.012, 0.11, 0.06), mass=0.06)
    base_d = {
        **base.model_dump(),
        "id": "place-trib-test",
        "world": str(kc_path),
        "movers": [],
        "robots": [{"name": "so101", "spawn": "bimanual_mount", "options": {"camera": False}}],
        "objects": [fork.model_dump()],
        "category": ["pickup"],
        "success": {"held": {"entity": "spoon"}},
        "limit_s": 10.0,
    }
    p1, p2 = MujocoPlant(), MujocoPlant()
    try:
        p1.build(Case.model_validate(base_d), 0)
        p2.build(Case.model_validate({**base_d, "physics": "calibrated"}), 0)
        # Zero extra geoms, bodies, or DOFs between basic and calibrated!
        assert p2.model.ngeom == p1.model.ngeom
        assert p2.model.nbody == p1.model.nbody
        assert p2.model.nv == p1.model.nv
        assert p2.model.npair > 0
        # Counter surface (`main_counter/top`) paired with `steel_smooth` spoon gets realistic low friction (< 0.4)
        top_gid = mujoco.mj_name2id(p2.model, mujoco.mjtObj.mjOBJ_GEOM, "place/main_counter/top")
        h_gid = mujoco.mj_name2id(p2.model, mujoco.mjtObj.mjOBJ_GEOM, "object/spoon/handle")
        found = [
            float(p2.model.pair_friction[pid, 0])
            for pid in range(p2.model.npair)
            if {int(p2.model.pair_geom1[pid]), int(p2.model.pair_geom2[pid])} == {top_gid, h_gid}
        ]
        assert found and found[0] < 0.40, found
    finally:
        p1.close()
        p2.close()


# ---------------------------------------------------------------------------- 4. STS3215 motors, overload & telemetry


def test_sts3215_calibrated_enforces_torque_current_overload_registers_and_reports_telemetry():
    """Live SO-101 calibrated bus test: Max_Torque_Limit, Protection_Current, Overload_Torque foldback, and telemetry."""
    base = load_case("cases/h1-go.yaml")
    case = _case_with(
        base,
        physics="calibrated",
        robots=[{"name": "so101", "spawn": "dining_arm", "options": {"camera": False}}],
    )
    plant = MujocoPlant()
    try:
        plant.build(case, 0)
        kit = plant.adapters["robot"]
        bus = sts3215.Bus(list(kit.servos.values()))

        # Enable gripper servo (ID 6) at P=16, Max_Torque_Limit=500 (50%), Protection_Current=250 (1.625 A)
        bus.feed(_write_pkt(6, sts3215.P_COEFFICIENT, [16]))
        bus.feed(_write_pkt(6, sts3215.MAX_TORQUE_LIMIT, [500 & 0xFF, 500 >> 8]))
        bus.feed(_write_pkt(6, sts3215.PROTECTION_CURRENT, [250 & 0xFF, 250 >> 8]))
        bus.feed(_write_pkt(6, sts3215.OVERLOAD_TORQUE, [25]))
        bus.feed(_write_pkt(6, sts3215.PROTECTION_TIME, [25]))  # 0.25 s continuous stall -> overload foldback
        bus.feed(_write_pkt(6, sts3215.PROTECTIVE_TORQUE, [20]))
        bus.feed(_write_pkt(6, sts3215.MAX_ACCELERATION, [254]))
        bus.feed(_write_pkt(6, sts3215.ACCELERATION, [254]))
        bus.feed(_write_pkt(6, sts3215.TORQUE, [1]))

        # Command jaw fully open -> verify non-zero Present_Velocity during motion
        hi_steps = kit.servos[6].range_max
        lo_steps = kit.servos[6].range_min
        bus.feed(_write_pkt(6, sts3215.GOAL_POS, [hi_steps & 0xFF, hi_steps >> 8]))
        # Run 0.05 s (jaw moving)
        dt = kit.control_dt
        for _ in range(round(.05 / dt)):
            kit.arm_servos.sense()
            kit.arm_servos.follow(dt)
            mujoco.mj_step(plant.model, plant.data)
        kit.arm_servos.sense()
        _, vel_steps = kit.servos[6].present()
        assert abs(vel_steps) > 50, f"expected live non-zero arm Present_Velocity under calibrated, got {vel_steps}"

        # Now command jaw closed past mechanical stop (hard stall!) to test Max_Torque_Limit=500 & overload foldback
        bus.feed(_write_pkt(6, sts3215.GOAL_POS, [lo_steps & 0xFF, lo_steps >> 8]))
        # Hold the jaw physically blocked at mid-open so it stalls against a solid load
        gq, gd = kit.arm.gq, kit.arm.gd
        peak_pre_overload = 0.0
        for _ in range(round(.16 / dt)):  # 0.16 s (< 0.25 s protection time)
            plant.data.qpos[gq] = 0.6
            plant.data.qvel[gd] = 0.0
            kit.arm_servos.follow(dt)
            peak_pre_overload = max(peak_pre_overload, abs(float(plant.data.ctrl[kit.arm.gact])))
        # 50% PWM across the fitted 2.48 ohm motor, below the C001 stall rating
        assert peak_pre_overload == pytest.approx(1.705, abs=.01), peak_pre_overload

        # Continue stalling past 0.25 s -> triggers Overload_Torque foldback to 20% (~0.68 Nm) + ERR_OVERLOAD status bit
        for _ in range(round(.24 / dt)):  # +0.24 s -> total 0.40 s > 0.25 s
            plant.data.qpos[gq] = 0.6
            plant.data.qvel[gd] = 0.0
            kit.arm_servos.follow(dt)
        kit.arm_servos.sense()
        post_overload = abs(float(plant.data.ctrl[kit.arm.gact]))
        telem = kit.servos[6].telemetry()
        assert post_overload <= 0.70, f"expected overload foldback <= 0.70 Nm, got {post_overload:.3f}"
        assert telem["status"] & sts3215.ERR_OVERLOAD
        assert telem["volts"] == pytest.approx(7.4, abs=0.1)
        assert telem["current_a"] > 0.3
        # Status packet over the Feetech bus carries the hardware overload error byte!
        reply, _ = bus.feed(b"\xff\xff\x06\x02\x01" + bytes([sts3215.checksum(b"\x06\x02\x01")]))
        assert reply and (reply[4] & sts3215.ERR_OVERLOAD)
    finally:
        plant.close()


# ---------------------------------------------------------------------------- 5. LeKiwi & TurtleBot3 wheel traction


def test_lekiwi_calibrated_omniwheel_traction_rolling_resistance_and_wall_wheelspin(held_lekiwi):
    """LeKiwi calibrated responds physically to floor material: faster coasting deceleration on rug, wheelspin on tile/wall."""
    base = load_case("cases/h1-go.yaml")

    def coast(spot: str) -> tuple[str, float, float]:
        case = _case_with(
            base,
            physics="calibrated",
            movers=[],
            robots=[{"name": "lekiwi", "spawn": spot, "options": {"camera": False}}],
        )
        plant = MujocoPlant()
        try:
            plant.build(case, 0)
            kit = plant.adapters["robot"]
            p0 = kit.view.pos().copy()
            surf = plant.surface_friction.surface_at(float(p0[0]), float(p0[1]))
            # Start rolling without slip. A moving chassis with stationary geared wheels is a
            # backdrive test and loses most of its momentum on either floor (test_lekiwi_wheels).
            # Both spawns face +x. Front wheel tangents project ±sin(60°) on the travel axis.
            radius = .0508
            inertia = sts3215_law.ARMATURE + .5 * .05 * radius**2
            mass = plant.model.body_subtreemass[kit.view.root]
            proj = np.array([-1, 0, 1]) * math.sqrt(3) / 2
            dof = kit.view.dadr
            plant.data.qvel[dof] = .35
            kit.wheel_speed[:] = proj * (.35 / radius * 4096 / math.tau)

            # Integrate the forward momentum budget. Shear at the tire cancels between wheel
            # and body. Subtract the gearbox losses to isolate rolling drag per kg (m/s).
            def momentum_per_kg():
                omega = kit.wheel_speed * (math.tau / 4096)
                return plant.data.qvel[dof] + inertia * (proj @ omega) / (mass * radius)

            initial = momentum_per_kg()
            gearbox = 0.0
            for _ in range(80):
                kit.step_body(0.0)
                mujoco.mj_step(plant.model, plant.data)
                omega = kit.wheel_speed * (math.tau / 4096)
                losses = sts3215_law.VISCOUS * omega + sts3215_law.FRICTION * np.sign(omega)
                gearbox += kit.control_dt * (proj @ losses) / (mass * radius)
            return surf, float(plant.data.qvel[dof]), initial - momentum_per_kg() - gearbox
        finally:
            plant.close()

    surf_tile, v_tile, drag_tile = coast("kitchen")
    surf_rug, v_rug, drag_rug = coast("living_rug")
    assert surf_tile == "ceramic_glossy" and surf_rug == "fabric_rug"
    assert .35 > v_tile > v_rug > 0
    assert drag_rug > drag_tile + .15
    assert drag_tile == pytest.approx(.012 * 9.81 * .4, abs=.01)
    assert drag_rug == pytest.approx(.075 * 9.81 * .4, abs=.01)

    # Wheelspin test: command max forward wheel speed on slick kitchen tile -> wheels break traction & report slip
    case_tile = _case_with(
        base,
        physics="calibrated",
        movers=[],
        robots=[{"name": "lekiwi", "spawn": "kitchen", "options": {"camera": False}}],
    )
    plant = MujocoPlant()
    try:
        plant.build(case_tile, 0)
        kit = plant.adapters["robot"]
        bus = sts3215.Bus(list(kit.servos.values()))
        # Forward drive on 3 omniwheels: left (-1800), back (0), right (+1800) ticks/s
        for sid, raw in zip((7, 8, 9), (-1800, 0, 1800)):
            bus.feed(_write_pkt(sid, sts3215.MODE, [1]))
            bus.feed(_write_pkt(sid, sts3215.MAX_ACCELERATION, [254]))  # LeRobot configure_motors
            bus.feed(_write_pkt(sid, sts3215.ACCELERATION, [254]))
            bus.feed(_write_pkt(sid, sts3215.TORQUE, [1]))
            enc = sts3215.sign_magnitude(raw, 15)
            bus.feed(_write_pkt(sid, sts3215.GOAL_VEL, [enc & 0xFF, enc >> 8]))
        slipped = False
        peak_curr = 0.0
        for _ in range(30):  # 150 ms aggressive launch on slick tile (5 ms steps)
            kit.step_body(0.0)
            mujoco.mj_step(plant.model, plant.data)
            kit.sense_body()
            slipped = slipped or bool(kit.wheel_slipping[0] or kit.wheel_slipping[2])
            peak_curr = max(peak_curr, float(kit.servos[7].telemetry()["current_a"]))
        assert slipped, "expected omniwheel rollers to break traction on rapid launch on kitchen tile"
        # Launch current spike drops once wheels reach cruise speed
        assert peak_curr > 0.5 and kit.servos[7].telemetry()["current_a"] < peak_curr
    finally:
        plant.close()


def test_turtlebot3_calibrated_spatial_wheel_pairs_and_perturbation_friction_scale():
    """TurtleBot3 calibrated dynamically updates wheel-floor friction across rooms and preserves `friction_scale`."""
    base = case_for(load_case("cases/h1-go.yaml"), "turtlebot3")
    case = _case_with(
        base,
        physics="calibrated",
        perturbations=Perturbations(friction_scale=(0.5, 0.5)).model_dump(),
    )
    plant = MujocoPlant()
    try:
        plant.build(case, 0)
        m, d = plant.model, plant.data
        sf = plant.surface_friction
        assert sf is not None and sf.active and sf.friction_scale == pytest.approx(0.5)
        # Find a wheel-floor pair
        floor_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        wpid = next(pid for pid in range(m.npair) if floor_gid in (int(m.pair_geom1[pid]), int(m.pair_geom2[pid])))
        # Move robot to kitchen ceramic tile (mu=0.55 * 0.5 = 0.275) vs living rug (mu=0.92 * 0.5 = 0.46)
        root = plant.adapters["robot"].view.root
        qadr = int(m.jnt_qposadr[m.body_jntadr[root]])
        d.qpos[qadr : qadr + 2] = [10.5, 7.0]  # kitchen ceramic tile
        mujoco.mj_forward(m, d)
        sf.sync(m, d)
        mu_tile = float(m.pair_friction[wpid, 0])

        d.qpos[qadr : qadr + 2] = [5.75, 2.0]  # living rug
        mujoco.mj_forward(m, d)
        sf.sync(m, d)
        mu_rug = float(m.pair_friction[wpid, 0])

        assert mu_tile == pytest.approx(0.55 * 0.5, abs=1e-4)
        assert mu_rug == pytest.approx(0.92 * 0.5, abs=1e-4)
    finally:
        plant.close()


# ---------------------------------------------------------------------------- 6. Fleet limits & battery sag


def test_fleet_calibrated_motor_limits_and_realism_battery_sag_on_position_servos():
    """Stretch 3 / ALOHA / G1 enforce finite calibrated force limits; battery sag weakens position servos without warping goals."""
    base = load_case("cases/h1-go.yaml")

    # 1. Stretch 3 basic (unbounded gripper) vs calibrated (20 N gripper + traction-capped base drive)
    c_basic = _case_with(base, robots=[{"name": "stretch3", "spawn": "kitchen", "options": {"camera": False}}])
    c_calibrated = _case_with(
        base,
        physics="calibrated",
        robots=[{"name": "stretch3", "spawn": "kitchen", "options": {"camera": False}}],
        realism=Realism(battery_sag_pct=40.0).model_dump(),
        limit_s=10.0,
    )
    p1, p2 = MujocoPlant(), MujocoPlant()
    try:
        p1.build(c_basic, 0)
        p2.build(c_calibrated, 0)
        aid1 = mujoco.mj_name2id(p1.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "robot/gripper")
        aid2 = mujoco.mj_name2id(p2.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "robot/gripper")
        assert not bool(p1.model.actuator_forcelimited[aid1])
        assert bool(p2.model.actuator_forcelimited[aid2])
        assert p2.model.actuator_forcerange[aid2].tolist() == [-20.0, 20.0]

        # Test RealismEngine battery sag on force-limited position servo (at t = 5.0 s -> 20% sag -> scale = 0.80)
        p2.data.time = 5.0
        p2.data.ctrl[aid2] = 0.04
        p2._realism.before_control(p2.data.time, p2.adapters)
        assert float(p2.data.ctrl[aid2]) == pytest.approx(0.04)  # position angle setpoint NEVER warped!
        assert float(p2.model.actuator_forcerange[aid2, 1]) == pytest.approx(20.0 * 0.80, abs=1e-4)
        p2._realism.after_step(p2.data, p2.model)
        # The recorder must still see the effective limit. Repeated ticks derive it from nominal.
        assert p2.model.actuator_forcerange[aid2, 1] == pytest.approx(16)
        p2._realism.before_control(p2.data.time, p2.adapters)
        assert p2.model.actuator_forcerange[aid2, 1] == pytest.approx(16)
        p2._realism.before_control(0.0, p2.adapters)
        assert p2.model.actuator_forcerange[aid2, 1] == pytest.approx(20)

        # Verify Stretch 3 calibrated planar drive force is traction-capped by mu(rubber_tire, ceramic_glossy) * m * g
        ad = p2.adapters["robot"]
        ad.command({"verb": "move_by_speed", "vx": 0.6, "vy": 0.0, "yaw_rate": 0.0}, 0.0)
        ad.control(0.0)
        f_applied = math.hypot(float(p2.data.xfrc_applied[ad.view.root, 0]), float(p2.data.xfrc_applied[ad.view.root, 1]))
        f_traction = contact_pair("rubber_tire", "ceramic_glossy").mu_slide * ad._total_mass * 9.81
        assert f_applied <= f_traction + 1e-3, (f_applied, f_traction)
    finally:
        p1.close()
        p2.close()

    # 2. Battery sag propagates voltage directly into SO-101 calibrated STS3215 law (weakening stall torque & Present_Voltage)
    c_so = _case_with(
        base,
        physics="calibrated",
        robots=[{"name": "so101", "spawn": "dining_arm", "options": {"camera": False}}],
        realism=Realism(battery_sag_pct=40.0).model_dump(),
        limit_s=10.0,
    )
    ps = MujocoPlant()
    try:
        ps.build(c_so, 0)
        ps.data.time = 10.0  # full 40% sag -> scale = 0.60 -> V = 4.44 V
        ps._realism.before_control(ps.data.time, ps.adapters)
        assert ps.adapters["robot"].arm_servos.supply_v == pytest.approx(sts3215_law.SUPPLY_V * 0.60, abs=1e-4)
    finally:
        ps.close()


# ---------------------------------------------------------------------------- 7. Resource usage & performance gate


@pytest.mark.xdist_group("realtime")  # Compare both physics loops on the same class of CPU.
def test_calibrated_tribology_and_motor_overhead_stays_minimal():
    """Resource budget: zero extra geoms/DOFs, lean pair counts, .mjb cache hits, and negligible step overhead."""
    base = load_case("cases/h1-go.yaml")
    fork = ObjectSpec(name="fork", at="dining_arm", shape="cutlery", size=(0.012, 0.11, 0.06), mass=0.065)
    c_basic = _case_with(
        base,
        robots=[{"name": "so101", "spawn": "dining_arm", "options": {"camera": False}}],
        objects=[fork.model_dump()],
    )
    c_calibrated = _case_with(c_basic, physics="calibrated")

    p1, p2 = MujocoPlant(), MujocoPlant()
    try:
        p1.build(c_basic, 0)
        p2.build(c_calibrated, 0)
        assert p2.model.nbody == p1.model.nbody
        assert p2.model.nv == p1.model.nv
        assert p2.model.ngeom == p1.model.ngeom
        assert 0 < p2.model.npair < 80, f"expected lean pair count < 80, got {p2.model.npair}"

        # Warm up & time 500 physics steps (1.0 s sim time)
        for _ in range(50):
            mujoco.mj_step(p1.model, p1.data)
            p2.surface_friction.sync(p2.model, p2.data)
            p2.adapters["robot"].arm_servos.follow(0.002)
            mujoco.mj_step(p2.model, p2.data)

        t0 = time.process_time()
        for _ in range(500):
            mujoco.mj_step(p1.model, p1.data)
        dt_basic = time.process_time() - t0

        t0 = time.process_time()
        for _ in range(500):
            p2.surface_friction.sync(p2.model, p2.data)
            p2.adapters["robot"].arm_servos.follow(0.002)
            mujoco.mj_step(p2.model, p2.data)
        dt_calibrated = time.process_time() - t0

        # Both run far faster than real-time (< 0.5 s for 1.0 s sim) and calibrated adds minimal overhead
        assert dt_calibrated < 0.5, f"calibrated too slow: {dt_calibrated:.3f} s for 500 steps"
        assert dt_calibrated < max(dt_basic * 1.8, dt_basic + 0.04), f"calibrated overhead too high: basic={dt_basic:.4f}s calibrated={dt_calibrated:.4f}s"
    finally:
        p1.close()
        p2.close()

    # Verify compiled .mjb / LRU model cache hits on repeated calibrated builds
    before_hits = model_cache.stats()["memory_hits"]
    p3 = MujocoPlant()
    try:
        p3.build(c_calibrated, 0)
        assert model_cache.stats()["memory_hits"] > before_hits
    finally:
        p3.close()


def test_stretch_holds_the_boot_tendon_and_passive_motion_does_not_start_the_solver():
    from rtb.core.episode import Episode

    case = load_case("suites/standard/cases/task-09-house-two-item-tidy.yaml")
    plant = MujocoPlant(direct_dev=True)
    ep = Episode(plant, case, seed=0)
    try:
        hand = plant.body().hand_pos()
        for _ in range(40):
            ep.tick()
        assert np.linalg.norm(plant.body().hand_pos()[:2] - hand[:2]) < 0.005
        assert ep.solver.referee.motion.t is None
        # An external displacement still affects the scene but is not solver activity.
        plant.data.qpos[plant.body()._free_qadr] += 0.08
        ep.tick()
        assert ep.solver.referee.motion.t is None
        assert plant.command({"verb": "move_by_speed", "vx": 0.3, "ttl_s": 1.0})["ok"]
        for _ in range(20):
            ep.tick()
        assert ep.solver.referee.motion.t > 2.05
    finally:
        ep.close()
        plant.close()
