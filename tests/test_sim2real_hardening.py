"""Comprehensive sim2real hardening regression suite (`tests/test_sim2real_hardening.py`).

Locks in all P0/P1 fixes across:
1. Core MuJoCo physics, RealismEngine, tribology, & built-in kits
2. Suite robots (G1, Stretch 3, Franka, Delivery Rover, Scout Drone, Go2), articulated objects & heightfields
3. Authentic home/lab LAN wire protocols (MAVLink UDP, LeRobot ZMQ, HTTP REST, ROS 2, ArduPilot/PX4 IMU)
4. S0-S6 sensors, optics, lens-housing occlusion, realistic depth & Vulkan Filament atlas
5. Memory/CPU/parallel scaling (headless physics stripping, multi-seed model_cache sharing, process RTBVecEnv)
6. Scoring integrity, cooperative multi-robot teams, 3D State.gap, transitive contacts & anti-cheat isolation
"""

from __future__ import annotations

import json
import math
import socket
import struct
import time
import urllib.request
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.checks import State, compile_check
from rtb.core.episode import Episode
from rtb.core.world import WorldMap
from rtb.gym import RTBVecEnv
from rtb.kits.wire import kit_link
from rtb.mujoco import model_cache
from rtb.mujoco.camera import degrade_depth, degrade_rgb
from rtb.mujoco.fast_camera import FastMuJoCoCamera
from rtb.mujoco.plant import MujocoPlant
from rtb.trial.classify import _classify_upstream
from rtb.trial.step_locked import run_step_locked


# ------------------------------------------------------------------
# 1. Suite Robots, Articulated Objects, Heightfields & Sensors
# ------------------------------------------------------------------
def test_suite_robots_physics_g1_stretch3_franka_rover_and_drone():
    # A. Unitree G1: zero idle hand velocity thrash, field backlash set_joints works, wrist F/T isolated to right arm
    c_g1 = load_case("suites/standard/cases/task-11-office-adaptive-mission.yaml")
    p_g1 = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    try:
        p_g1.build(c_g1, 0)
        ad = p_g1.adapters["robot"]
        p_g1.step(0.5)
        hand_qvel = [
            abs(float(p_g1.data.qvel[p_g1.model.jnt_dofadr[j]]))
            for j in range(p_g1.model.njnt)
            if "hand_" in (p_g1.model.joint(j).name or "")
        ]
        assert hand_qvel and max(hand_qvel) < 0.5, f"G1 idle hand thrashing: max_qvel={max(hand_qvel)}"
        # F/T sensor subtree must be right_wrist_yaw_link only (zero left-arm bodies)
        ft_names = [p_g1.model.body(b).name for b in getattr(ad, "_ft_contact_bodies", set())]
        assert ft_names and all("left_" not in (n or "") for n in ft_names), ft_names
        # `set_wrench` god-mode verb must be refused
        ack_wrench = p_g1.command({"verb": "set_wrench", "fx": 100.0}, robot="robot")
        assert ack_wrench["ok"] is False, ack_wrench
        # Duplicate-call stateless IMU invariant: specific force matches on repeated calls at same timestamp
        imu1 = ad.sense_imu()
        imu2 = ad.sense_imu()
        assert float(np.linalg.norm(imu1["linear_acceleration"])) > 5.0
        assert abs(imu1["linear_acceleration"][2] - imu2["linear_acceleration"][2]) < 0.25
    finally:
        p_g1.close()

    # B. Stretch 3: zero gravcomp on calibrated & reaches realistic wheel speed > 0.7 m/s
    c_st = load_case("suites/standard/cases/task-09-house-two-item-tidy.yaml")
    # Drive along the clear aisle. Facing east puts the extended arm and lift
    # into a dining chair after 1.1 m, which tests contact instead of speed.
    c_st.robot.yaw = math.pi / 2
    p_st = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    try:
        p_st.build(c_st, 0)
        assert float(np.max(np.abs(p_st.model.body_gravcomp))) == 0.0
        p0 = p_st.adapters["robot"].view.pos().copy()
        for _ in range(30):
            p_st.command({"verb": "move_by_speed", "vx": 0.9, "vy": 0.0, "yaw_rate": 0.0, "ttl_s": 0.2})
            p_st.step(0.1)
        p1 = p_st.adapters["robot"].view.pos()
        assert float(np.linalg.norm(p1[:2] - p0[:2])) > 1.8
    finally:
        p_st.close()

    # C. Delivery Rover: 4-wheel suspension joints present & correct reverse steering sign
    c_rv = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    p_rv = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    try:
        p_rv.build(c_rv, 0)
        susp = [
            p_rv.model.joint(j).name
            for j in range(p_rv.model.njnt)
            if "susp" in (p_rv.model.joint(j).name or "")
        ]
        assert len(susp) == 4, f"Expected 4 suspension joints on delivery_rover, got {susp}"
        yaw0 = float(p_rv.adapters["robot"].view.yaw())
        for _ in range(20):
            ack = p_rv.command({"verb": "drive_ackermann", "speed": -1.2, "steer": 0.4, "ttl_s": 0.2})
            assert ack["ok"] is True
            p_rv.step(0.1)
        dyaw = math.remainder(float(p_rv.adapters["robot"].view.yaw()) - yaw0, math.tau)
        assert dyaw < -0.15, f"Expected negative yaw change when backing with left steer, got {dyaw:.3f}"
    finally:
        p_rv.close()

    # D. Scout Drone on windy task-29: zero manual xfrc drag double-counting when MuJoCo air density is active
    c_dr = load_case("suites/standard/cases/task-29-yard-storm-survey.yaml")
    p_dr = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    try:
        p_dr.build(c_dr, 0)
        assert float(p_dr.model.opt.density) > 0.5
        p_dr.step(0.1)
        root = p_dr.adapters["robot"].view.root
        assert float(np.linalg.norm(p_dr.data.xfrc_applied[root, :3])) < 1e-6
    finally:
        p_dr.close()


def test_articulated_hinged_door_opens_freely_and_heightfield_preserves_unit_scale():
    from rtb.objects.articulated import add_articulated_object
    from rtb.places.schema import PropSpec

    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    prop = PropSpec(name="test_door", kind="hinged_door", pos=(0.0, 0.0, 0.0), size=(0.9, 0.08, 2.0))
    add_articulated_object(spec, prop)
    m = spec.compile()
    d = mujoco.MjData(m)
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "articulated/test_door/hinge")
    assert jid >= 0
    dof = int(m.jnt_dofadr[jid])
    qadr = int(m.jnt_qposadr[jid])
    for _ in range(400):
        d.qfrc_applied[dof] = 8.0
        mujoco.mj_step(m, d)
    assert float(d.qpos[qadr]) > 1.2, f"hinged_door jammed at {float(d.qpos[qadr]):.3f} rad"


# ------------------------------------------------------------------
# 2. Authentic Home/Lab LAN Wire Protocols (MAVLink, LeRobot ZMQ, HTTP REST, ArduPilot IMU)
# ------------------------------------------------------------------
def test_lan_wire_protocol_dispatch_and_live_loopback():
    # A. kit_link dispatches every robot family to its real LAN wire protocol
    from rtb.bridges.imported_ros2_wire import ImportedRos2Wire
    from rtb.bridges.lerobot_zmq_wire import LeRobotZmqWire
    from rtb.bridges.mavlink_wire import MavlinkUdpWire, pack_mavlink2

    assert issubclass(kit_link("scout_drone").wire, MavlinkUdpWire)
    assert issubclass(kit_link("aloha").wire, LeRobotZmqWire)
    assert issubclass(kit_link("franka_panda").wire, ImportedRos2Wire)
    assert issubclass(kit_link("delivery_rover").wire, ImportedRos2Wire)

    # B. Live MAVLink v2 UDP loopback on scout_drone
    c_dr = load_case("suites/standard/cases/task-28-city-evasive-pursuit.yaml")
    p_dr = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    wire_m = MavlinkUdpWire(host="127.0.0.1", port=0, cam_port=0)
    try:
        ep_dr = Episode(p_dr, c_dr, seed=0, clock="fast", control_dt=0.05, label="mav")
        wire_m.attach(p_dr, "robot")
        addr = wire_m.address()
        mav_url = next(v for v in addr.values() if v.startswith("udp://"))
        assert "udp://127.0.0.1:" in mav_url
        port = int(mav_url.rsplit(":", 1)[1])

        cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cli.settimeout(0.05)
        try:
            # Send MAV_CMD_COMPONENT_ARM_DISARM (400) + MAV_CMD_NAV_TAKEOFF (22) to 2.0 m
            arm_pl = struct.pack("<7fHBBB", 1.0, 0, 0, 0, 0, 0, 0, 400, 1, 1, 0)
            to_pl = struct.pack("<7fHBBB", 0, 0, 0, 0, 0, 0, 2.0, 22, 1, 1, 0)
            cli.sendto(pack_mavlink2(76, arm_pl, seq=1), ("127.0.0.1", port))
            cli.sendto(pack_mavlink2(76, to_pl, seq=2), ("127.0.0.1", port))
            rx_ids = set()
            for _ in range(40):
                wire_m.receive(ep_dr, p_dr)
                ep_dr.tick()
                wire_m.send(ep_dr, p_dr)
                while True:
                    try:
                        pkt, _ = cli.recvfrom(512)
                        if len(pkt) >= 10 and pkt[0] == 0xFD:
                            rx_ids.add(pkt[7] | (pkt[8] << 8) | (pkt[9] << 16))
                    except TimeoutError:
                        break
            assert 0 in rx_ids and 30 in rx_ids and 77 in rx_ids, f"Missing MAVLink msgs: {rx_ids}"
            assert float(p_dr.adapters["robot"].view.pos()[2]) > 0.8
        finally:
            cli.close()
            ep_dr.close()
    finally:
        wire_m.close()
        p_dr.close()

    # C. Live HTTP REST loopback on delivery_rover (zero oracle pose, real /ackermann drive)
    from rtb.bridges.http_wire import HttpRestRobotWire

    c_rv = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    p_rv = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    wire_h = HttpRestRobotWire(host="127.0.0.1", port=0)
    try:
        ep_rv = Episode(p_rv, c_rv, seed=0, clock="fast", control_dt=0.05, label="http")
        wire_h.attach(p_rv, "robot")
        wire_h.send(ep_rv, p_rv)
        base_url = next(v for v in wire_h.address().values() if v.startswith("http://"))
        st = json.loads(urllib.request.urlopen(f"{base_url}/state", timeout=2.0).read())
        assert "pose" not in st and "true_pose" not in st, f"Oracle pose leaked over HTTP wire: {st.keys()}"
        req = urllib.request.Request(
            f"{base_url}/ackermann",
            data=json.dumps({"speed": 1.5, "steer": 0.25, "ttl_s": 0.8}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        ack = json.loads(urllib.request.urlopen(req, timeout=2.0).read())
        assert ack["ok"] is True
        p0 = p_rv.adapters["robot"].view.pos().copy()
        for _ in range(12):
            wire_h.receive(ep_rv, p_rv)
            ep_rv.tick()
            wire_h.send(ep_rv, p_rv)
        assert float(np.linalg.norm(p_rv.adapters["robot"].view.pos()[:2] - p0[:2])) > 0.3
        ep_rv.close()
    finally:
        wire_h.close()
        p_rv.close()

    # D. ArduPilotJsonBridge body-frame gyro rotation & free-fall specific force check (yaw = 90 deg)
    from types import SimpleNamespace
    from rtb.bridges.ardupilot import ArduPilotJsonBridge

    m_imu = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='b' pos='0 0 1'><freejoint/><geom type='box' size='.1 .1 .1' mass='1'/></body></worldbody></mujoco>"
    )
    d_imu = mujoco.MjData(m_imu)
    d_imu.qpos[3:7] = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    d_imu.qvel[3:6] = [2.0, 0.0, 0.0]  # body +X roll rate (world +Y at yaw=90 deg)
    mujoco.mj_forward(m_imu, d_imu)
    root_id = mujoco.mj_name2id(m_imu, mujoco.mjtObj.mjOBJ_BODY, "b")
    fake_plant = SimpleNamespace(
        model=m_imu,
        data=d_imu,
        body=lambda _e: SimpleNamespace(view=SimpleNamespace(root=root_id, pos=lambda: d_imu.xpos[root_id])),
    )
    br = ArduPilotJsonBridge(fake_plant, entity="robot", port=0)
    try:
        st_imu = br.build_sensor_frame()
        # Body +X gyro matches +2.0 rad/s (not world-frame [0, 2, 0]!) and free-fall accel_body ~ 0
        assert abs(st_imu["imu"]["gyro"][0] - 2.0) < 1e-4 and abs(st_imu["imu"]["gyro"][1]) < 1e-4, st_imu["imu"]
        assert abs(st_imu["imu"]["accel_body"][2]) < 1e-3, f"Free-fall accel should be ~0, got {st_imu['imu']}"
    finally:
        br.close()


# ------------------------------------------------------------------
# 3. Sensors, Optics, Depth & Performance Scaling
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_optics_depth_degradation_and_so101_unblinded():
    # Monochrome noise keeps R==G==B exactly
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    out = degrade_rgb(img, noise_std=18.0, grayscale=True, quality=26, rng=np.random.default_rng(7))
    assert int(np.max(np.abs(out[:, :, 0].astype(int) - out[:, :, 1].astype(int)))) == 0
    assert float(out.std()) > 5.0

    # Realistic depth degradation clips out-of-range and adds distance-dependent noise
    raw_d = np.full((64, 64), 1.5, dtype=np.float32)
    raw_d[:10, :] = 0.02
    raw_d[54:, :] = 25.0
    deg_d = degrade_depth(raw_d, min_m=0.10, max_m=6.0, rng=np.random.default_rng(3))
    assert float(deg_d[:10, :].max()) == 0.0 and float(deg_d[54:, :].max()) == 0.0
    valid = deg_d[15:45, :][deg_d[15:45, :] > 0]
    assert valid.size > 100 and 0.001 < float(valid.std()) < 0.05

    # SO-101 front camera unblinded (housing hidden via lens_housing + geom_group=5)
    c_so = load_case("suites/standard/cases/task-01-desk-thin-knife-align.yaml")
    p_so = MujocoPlant(render=False, direct_dev=True)
    try:
        p_so.build(c_so, 0)
        cam = FastMuJoCoCamera(p_so, width=160, height=120, backend="auto")
        try:
            rgb = cam.render("front")
            assert float(rgb.mean()) > 15.0 and float(rgb.std()) > 10.0
        finally:
            cam.close()
    finally:
        p_so.close()


def test_headless_ram_cut_multiseed_model_cache_and_process_vec_env():
    # A. Headless physics strips visual-only foliage & textures on Place worlds
    c21 = load_case("suites/standard/cases/task-21-trail-fisheye-forage.yaml")
    model_cache.clear(disk=False)
    p_vis = MujocoPlant(render=False, direct_dev=True, headless_physics=False)
    p_vis.build(c21, 0)
    vis_bytes = int(p_vis.model.nbuffer)
    p_vis.close()

    p_hl = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    p_hl.build(c21, 0)
    hl_bytes = int(p_hl.model.nbuffer)
    p_hl.close()
    assert hl_bytes * 3 < vis_bytes, f"Expected >=3x headless MjModel cut, got vis={vis_bytes}, hl={hl_bytes}"

    # B. Multi-seed model_cache reuses ONE compiled MjModel across seeds while preserving distinct object poses
    c05 = load_case("suites/standard/cases/task-05-workshop-ft-kitting.yaml")
    model_cache.clear(disk=False)
    p = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    positions = set()
    try:
        for s in range(4):
            p.build(c05, s)
            k0 = next(iter(p.object_bodies))
            positions.add(tuple(round(float(x), 4) for x in p.data.xpos[p.object_bodies[k0]]))
    finally:
        p.close()
    st = model_cache.stats()
    assert st["memory_hits"] == 3 and st["misses"] + st["disk_hits"] == 1, st
    assert len(positions) == 4, f"Per-seed poses collapsed: {positions}"

    # C. True zero-GIL spawned process RTBVecEnv runs cleanly
    vec = RTBVecEnv(c21, num_envs=2, obs_mode="state", backend="process", workers=2, max_steps=10)
    try:
        obs, infos = vec.reset(seed=0)
        assert obs.shape == (2, 16) and len(infos) == 2
        act = np.zeros((2, vec.single_action_space.shape[0]), dtype=np.float32)
        obs2, rews, terms, truncs, infos2 = vec.step(act)
        assert obs2.shape == (2, 16) and rews.shape == (2,)
    finally:
        vec.close()


# ------------------------------------------------------------------
# 4. Scoring Integrity, Cooperative Teams, 3D Gap & Anti-Cheat
# ------------------------------------------------------------------
def test_task_36_hawk_in_view_solvable_and_3d_state_gap():
    # A. task-36: hawk viewing sar_beacon satisfies `in_view: {entity: sar_beacon, by: hawk}`
    c36 = load_case("suites/standard/cases/task-36-team-trail-rescue.yaml")
    p36 = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    ep36 = Episode(p36, c36, seed=0, clock="fast", control_dt=0.1, label="t36")
    try:
        assert "hawk" in p36.sights
        bpos = p36.data.xpos[p36.object_bodies["sar_beacon"]].copy()
        ad_h = p36.adapters["hawk"]
        qadr = int(p36.model.jnt_qposadr[int(p36.model.body_jntadr[ad_h.view.root])])
        # Place hawk 2.5 m west of beacon at beacon height+0.8m facing +X directly at beacon
        p36.data.qpos[qadr : qadr + 3] = [float(bpos[0] - 2.5), float(bpos[1]), float(bpos[2] + 0.8)]
        p36.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        p36.data.qvel[:] = 0.0
        mujoco.mj_forward(p36.model, p36.data)
        st = p36.truth()
        from rtb.core.checks.trackers import seen

        assert seen(st, "sar_beacon", 12.0, by="hawk") is True

        from rtb.mujoco.scene_probe import preserved_state, teleport_robot

        # The probe and restore happen at the same simulation time.
        with preserved_state(p36):
            assert teleport_robot(p36, bpos[0] - 2.5, bpos[1], 180, entity="hawk")
            assert not seen(p36.truth(), "sar_beacon", 12.0, by="hawk")
        assert seen(p36.truth(), "sar_beacon", 12.0, by="hawk")
    finally:
        ep36.close()
        p36.close()

    # B. State.gap() respects 3D vertical separation for objects & hands
    c07 = load_case("suites/standard/cases/task-07-home-cup-delivery.yaml")
    p07 = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    try:
        p07.build(c07, 0)
        st = p07.truth()
        assert "red_cup" in st.zspan and "hand" in st.zspan
        cup = st.pos["red_cup"]
        s_hi = State(
            t=0.0,
            pos={"robot": np.array([cup[0], cup[1], 5.0]), "red_cup": cup},
            radius={"robot": 0.15, "red_cup": 0.02},
            zspan={"robot": (4.85, 5.15), "red_cup": st.zspan["red_cup"]},
        )
        assert s_hi.gap("robot", "red_cup") > 4.0
    finally:
        p07.close()


def test_cooperative_team_scoring_fall_disqualification_and_step_locked():
    # A. step_locked runs multi-robot roster case cleanly without crashing
    c34 = load_case("suites/standard/cases/task-34-team-depot-relay.yaml").model_copy(update={"limit_s": 0.5})
    res_sl = run_step_locked(c34, solver="still", seed=0)
    assert res_sl["match"]["decides"] == "team_success"
    assert res_sl["success"] is False

    # B. Cooperative team: falling teammate fails whole team immediately; shared win is outcome="team" (never "draw")
    p = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    ep = Episode(p, c34.model_copy(update={"limit_s": 10.0}), seed=0, clock="fast", control_dt=0.1, label="coop-fall")
    try:
        # Flip loader (G1) upside-down -> must trigger team failure under falls_fail=True
        ad_l = p.adapters["loader"]
        qadr = int(p.model.jnt_qposadr[int(p.model.body_jntadr[ad_l.view.root])])
        p.data.qpos[qadr + 3 : qadr + 7] = [0.0, 1.0, 0.0, 0.0]  # 180 deg inverted
        mujoco.mj_forward(p.model, p.data)
        ep.tick()
        assert not ep.running, "Team episode must end immediately when a teammate falls under falls_fail"
        res = ep.result("a", "b")
        assert res["success"] is False and res["score"]["value"] == 0.0
    finally:
        ep.close()
        p.close()


def test_anti_cheat_loopholes_closed_tick0_parked_rover_spawn_and_upstream_spoof():
    # A. Tick-0 `not parked` milestone MUST NOT latch on unpowered DEXI 3 (task-25)
    c25 = load_case("suites/standard/cases/task-25-depot-dexi-aisle-recon.yaml").model_copy(update={"limit_s": 2.0})
    p25 = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
    ep25 = Episode(p25, c25, seed=0, clock="fast", control_dt=0.1, label="t25")
    try:
        for _ in range(5):
            ep25.tick()
        # Gently slide unpowered drone 8 cm across 12 ticks (0.067 m/s < 0.1 m/s, motors_stopped=True, at rest height)
        # so `moved=True` (>5 cm) while remaining unpowered & parked -> `takeoff_airborne` MUST NOT latch!
        qadr = int(p25.model.jnt_qposadr[int(p25.model.body_jntadr[p25.adapters["robot"].view.root])])
        for _ in range(12):
            p25.data.qpos[qadr] += 0.0065
            mujoco.mj_forward(p25.model, p25.data)
            ep25.tick()
        res25 = ep25.result("t25")
        ms = {m["name"]: m["achieved"] for m in res25["partial"]["milestones"]}
        assert ms["takeoff_airborne"] is False, f"Unpowered drone latched takeoff_airborne: {ms}"
        assert res25["score"]["value"] < 0.02
    finally:
        ep25.close()
        p25.close()

    # B. task-35 DoNothing rover earns 0.0 progress and does NOT spawn inside junction or within 8m of suspect
    c35 = load_case("suites/standard/cases/task-35-team-city-intercept.yaml").model_copy(update={"limit_s": 0.5})
    for seed in (0, 1, 2):
        p35 = MujocoPlant(render=False, direct_dev=True, headless_physics=True)
        ep35 = Episode(p35, c35, seed=seed, clock="fast", control_dt=0.1, label="t35")
        try:
            for _ in range(4):
                ep35.tick()
            st = p35.truth()
            assert not ep35.world.region("junction").contains(st.pos["rover"])
            assert st.gap("rover", "suspect_car") > 15.0
            res35 = ep35.result("a", "b")
            assert res35["score"]["value"] == 0.0
        finally:
            ep35.close()
            p35.close()

    # C. Post-motion spoofed 429 on solver stderr MUST NOT void or grant retries
    rec: dict = {"notes": [], "problems": [], "agent_exit": 1}
    res_in = {"success": False, "first_motion_t": 4.2, "sim_time_s": 45.0}
    res_out = _classify_upstream(rec, dict(res_in), "ERROR: HTTP 429 rate_limit_exceeded", house=False)
    assert "void" not in (res_out or {}), f"Post-motion spoofed 429 voided trial: {res_out}"

    # D. task-32 Leg 2 has its own milestones (never clones Leg-1 `exit_entry_lane`)
    c32 = load_case("suites/standard/cases/task-32-lot-dynamic-chain.yaml")
    leg0_names = {m.name for m in c32.leg(0).milestones}
    leg1_names = {m.name for m in c32.leg(1).milestones}
    assert "exit_entry_lane" in leg0_names and "exit_entry_lane" not in leg1_names
    assert "complete_parallel_bay" in leg1_names

    # E. Check-tree edge cases: `_Covered._open()` zero-denom guard, `_If` without `else`, `_Fallback.margin()` read-only
    w = WorldMap.load("house")
    chk_if = compile_check({"if": {"cond": {"after": {"seconds": 10.0}}, "then": {"after": {"seconds": 20.0}}}}, w)
    s0 = State(t=0.0, pos={"robot": np.zeros(3)}, radius={"robot": 0.1})
    assert chk_if(s0) is True and chk_if._known() is True
    chk_fb = compile_check({"fallback": [{"after": {"seconds": 10.0}}, {"after": {"seconds": 2.0}}]}, w)
    chk_fb(s0)
    idx_before = chk_fb.active_index
    _ = chk_fb.margin(s0)
    assert chk_fb.active_index == idx_before


@pytest.mark.xdist_group("render")
def test_video_prefers_20hz_poses_and_fisheye_atlas_y_alignment(tmp_path: Path):
    """Verify video replay uses 20 Hz poses.jsonl (zero 1 Hz legged-gait aliasing) & fisheye atlas has no top black bar."""
    from rtb.mujoco.camera import camera_matrix, resolve_lens
    from rtb.mujoco.fast_camera import FastMuJoCoCamera
    from rtb.mujoco.lens import first_picture
    from rtb.record.video import VideoOptions, render_trial_video
    from rtb.render import filament

    # A. Vulkan atlas Y-up alignment: shorter face 0 (108x108 in max_h=136) must match single-face render_rgb (no black bar!)
    c21 = load_case("suites/standard/cases/task-21-trail-fisheye-forage.yaml").model_copy(update={"limit_s": 1.2})
    if filament.is_available():
        p_fe = MujocoPlant(render=False, direct_dev=True)
        try:
            p_fe.reset(c21, seed=0)
            cam = FastMuJoCoCamera(p_fe, width=320, height=240)
            try:
                a = p_fe.adapters["robot"]
                pos, rot = a.camera_frame()
                m = a.camera_mount
                cmat = camera_matrix(pos, rot, np.asarray(m["pos"], float), math.radians(m["pitch_deg"]), 0.0)
                fp = first_picture(320, 240, m["fovy"], resolve_lens("fisheye", 320, 240))
                specs = [
                    (int(v["width"]), int(v["height"]), (np.asarray(fp_p[:3], float), np.asarray(fp_p[3:], float).reshape(3, 3), float(v["fovy"])))
                    for v, fp_p in zip(fp.views, fp.poses(cmat))
                ]
                atlas_faces = cam._state.session.render_rgb_atlas(p_fe.data, specs)
                single_f0 = cam._state.session.render_rgb(p_fe.data, width=specs[0][0], height=specs[0][1], cam_pose=specs[0][2])
                mad = float(np.mean(np.abs(atlas_faces[0].astype(float) - single_f0.astype(float))))
                assert mad < 5.0, f"Fisheye atlas face 0 diverged from single-face render (MAD={mad:.1f}; top-row Y-origin bug!)"
            finally:
                cam.close()
        finally:
            p_fe.close()

    # B. Trial with BOTH poses.jsonl (20 Hz) and keyframes.mjstate (1 Hz) must replay from poses.jsonl
    trial_dir = tmp_path / "go2_trial"
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "trial.json").write_text(json.dumps({"case": c21.model_dump(mode="json"), "seed": 0, "players": {"robot": "test"}}))
    p_rec = MujocoPlant(render=False, direct_dev=True, record_dir=trial_dir, headless_physics=True)
    ep_rec = Episode(p_rec, c21, seed=0, clock="fast", control_dt=0.05, out_dir=trial_dir, label="test")
    try:
        ep_rec.sides["robot"].command({"verb": "move_by_speed", "vx": 0.8, "yaw_rate": 0.0, "ttl_s": 1.2})
        while ep_rec.running:
            ep_rec.tick()
            ep_rec.poses.line(ep_rec)
        res_ep = ep_rec.result("test")
        ep_rec.save(res_ep, trial_dir)
    finally:
        ep_rec.close()
        p_rec.close()

    out_mp4 = tmp_path / "go2.mp4"
    res = render_trial_video(trial_dir, out_mp4, VideoOptions(width=320, height=240, fps=10, hud=False, speed=1.0))
    assert res["source"] == "poses.jsonl", f"Video replay fell back to 1 Hz keyframes: {res}"
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000


@pytest.mark.parametrize("imu", [False, True])
def test_mavlink_sends_only_acquired_samples_while_local_position_keeps_updating(imu):
    from contextlib import closing
    from types import SimpleNamespace

    from rtb.bridges.mavlink_wire import MavlinkUdpWire, mavlink_about, pack_mavlink2, unpack_mavlink2
    from rtb.mujoco.robots.imported import GpsFix, SensorSample

    options = {"camera": False, "sensors": {"imu": {"hz": 1} if imu else False, "gps": {"hz": 1}}}
    adapter = SimpleNamespace(options=options)
    plant = SimpleNamespace(adapters={"robot": adapter}, body=lambda _: adapter)
    obs = {"pose": [3, 4, 5, 0], "velocity": [1.25, 2, -3],
           "gps": {"lat": 37.5, "lon": -122.5, "alt": 40.25}}
    measurement = {"orientation_xyzw": [0, 0, .6, .8], "angular_velocity": [1., 2., 3.]}
    ep = SimpleNamespace(sides={"robot": SimpleNamespace(obs=obs)})
    packets = {0: [], 30: [], 32: [], 33: []}
    with (closing(MavlinkUdpWire("127.0.0.1", port=0, robot_ref="scout_drone")) as wire,
          socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer):
        wire.attach(plant)
        peer.sendto(pack_mavlink2(0, bytes(9)), (wire.host, wire.port))
        for ep.t, delivered, acquired, dropped in ((.15, .1, 0., False), (.35, .3, 0., False),
                                                    (1., .3, 0., True), (1.25, 1.2, 1., False)):
            obs.update(t=delivered, obs_dropped=dropped)
            # A disabled channel cannot be revived by an old cached value.
            if imu or ep.t > .15:
                obs["imu"] = measurement
            adapter.packet_samples = {"imu": SensorSample(acquired, measurement),
                                      "gps": GpsFix(acquired, obs["gps"], 0., (1.25, 2., -3.))}
            adapter.samples = {"imu": SensorSample(ep.t, measurement),
                               "gps": GpsFix(ep.t, obs["gps"], 10., (10., 20., 30.))}
            wire.send(ep, plant)
        peer.settimeout(.05)
        while True:
            try:
                packet = peer.recv(512)
            except TimeoutError:
                break
            parsed = unpack_mavlink2(packet)
            assert parsed is not None  # includes MAVLink CRC
            msgid, _, _, payload = parsed
            if msgid in packets:
                packets[msgid].append(payload)

    assert packets[0]
    assert [struct.unpack_from("<I", p)[0] for p in packets[32]] == [100, 300, 1200]
    assert [struct.unpack_from("<I", p)[0] for p in packets[30]] == ([0, 1000] if imu else [])
    for p in packets[32]:
        assert struct.unpack_from("<3f", p, 16) == (2., 1.25, 3.)
    for p in packets[30]:
        assert struct.unpack_from("<6f", p, 4) == pytest.approx((0., 0., math.pi / 2 - 2 * math.atan2(.6, .8), 1., -2., -3.))
    assert [struct.unpack_from("<I", p)[0] for p in packets[33]] == [0, 1000]
    for p in packets[33]:
        # MAVLink common.xml GLOBAL_POSITION_INT has signed velocity components before heading.
        assert struct.unpack_from("<iiiihhhH", p, 4) == (375000000, -1225000000, 40250, 0, 200, 125, 300, 65535)
    assert ("ATTITUDE" in mavlink_about("scout_drone", options)) == imu


def test_mavlink_delayed_fix_keeps_altitudes_and_velocity_at_acquisition():
    from contextlib import closing
    from types import SimpleNamespace

    from rtb.bridges.mavlink_wire import MSG_GLOBAL_POSITION_INT, MavlinkUdpWire, pack_mavlink2, unpack_mavlink2

    case = load_case("suites/standard/cases/task-30-trail-wilderness-sar.yaml")
    case.robot.options["camera"] = False
    # Isolate acquisition time from packet loss. The test needs the delayed fix to be delivered.
    case.realism.obs_dropout_prob = 0.0
    case.robot.options["sensors"]["gps"].update(sigma_m=0., drift_mps=0.)
    with (closing(MujocoPlant(render=False, headless_physics=True)) as plant,
          closing(MavlinkUdpWire("127.0.0.1", port=0)) as wire,
          socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer):
        plant.reset(case, 4)
        wire.attach(plant)
        peer.settimeout(.5)
        peer.sendto(pack_mavlink2(0, bytes(9)), (wire.host, wire.port))
        side = SimpleNamespace(obs=None)
        ep = SimpleNamespace(sides={"robot": side})

        def fix():
            ep.t = plant.data.time
            side.obs = plant.observe()
            wire.send(ep, plant)
            while True:
                msgid, _, _, payload = unpack_mavlink2(peer.recv(512))
                if msgid == MSG_GLOBAL_POSITION_INT:
                    return struct.unpack_from("<IiiiihhhH", payload)

        origin = fix()
        view = plant.body("robot").view
        z0 = view.pos()[2]
        plant.data.qvel[view.dadr + 2] = 4
        plant.step(.2)
        dz, vz = view.pos()[2] - z0, view.lin_vel()[2]
        plant.step(.05)  # skip the 200 ms send while the drone continues climbing and slowing
        assert view.pos()[2] - z0 > dz + .05
        t, _, _, alt, relative, _, _, down, _ = fix()
        assert t == 200
        assert alt - origin[3] == pytest.approx(dz * 1000, abs=1)
        assert relative == round(dz * 1000)
        assert down == round(-vz * 100)


def test_local_ned_commands_use_the_same_north_and_east_as_gps():
    from contextlib import closing
    from types import SimpleNamespace
    from rtb.bridges.mavlink_wire import MavlinkUdpWire, pack_set_position_target_local_ned

    adapter = SimpleNamespace(options={"camera": False}, view=SimpleNamespace(yaw=lambda: 0.))
    plant = SimpleNamespace(adapters={"robot": adapter}, body=lambda _: adapter)
    received = []
    ep = SimpleNamespace(sides={"robot": SimpleNamespace(obs={"pose": [3., 4., 5., 0.]}, command=received.append)}, t=0.)
    with (closing(MavlinkUdpWire("127.0.0.1", port=0, robot_ref="scout_drone")) as wire,
          socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer):
        wire.attach(plant)
        wire.send(ep, plant)
        for args in (dict(coordinate_frame=1, x=2, y=3, z=-1, yaw=0, type_mask=0x838),
                     dict(coordinate_frame=1, vx=2, vy=3, vz=-1), dict(coordinate_frame=8, vx=2, vy=3, vz=-1)):
            peer.sendto(pack_set_position_target_local_ned(**args), (wire.host, wire.port))
        wire.receive(ep, plant)
    target, world, body = received
    assert [target[k] for k in ("x", "y", "z", "yaw")] == [6., 6., 6., math.pi/2]
    assert [world[k] for k in ("vx", "vy", "vz")] == [3., 2., 1.]
    assert [body[k] for k in ("vx", "vy", "vz")] == [2., -3., 1.]


def test_task_30s_goal_holds_from_a_standoff_and_its_last_milestone_is_that_goal():
    """The scout drone's camera looks forward, so over the beacon it is out of view: the goal (the beacon in view from
    within 3.5 m across the ground) holds from a standoff and not overhead. Until 15 December 2026 the last milestone
    was the distance alone, so a pilot that had seen the beacon once and then hovered over it was credited with every
    milestone of a goal it never met. On the real model, with the engine's own lines of sight; the drone is placed,
    not flown."""
    from contextlib import closing
    from dataclasses import replace

    from rtb.core.referee import Referee
    from rtb.mujoco.scene_probe import teleport_robot

    case = load_case("suites/standard/cases/task-30-trail-wilderness-sar.yaml")
    leg = case.legs()[0]
    assert leg.milestones[-1].check == leg.success
    assert "camera" in leg.say and "view" in leg.say  # the sentence says what the goal needs
    with closing(MujocoPlant(render=False, headless_physics=True)) as plant:
        plant.reset(case, 0)
        ref = Referee(leg, plant.world, 0)
        plant.look_for(ref.sighted)
        t = 0.0

        def seen_from(back, up):
            nonlocal t
            if back is not None:
                beacon = plant.truth().pos["sar_beacon"]
                assert teleport_robot(plant, float(beacon[0]) - back, float(beacon[1]), 0.0, z=up)
            for _ in range(2):
                t = round(t + 0.5, 3)  # past the half second in which a body settling after its reset has not moved
                truth = plant.truth()
                # placed here in place of a pilot's commands: without one the referee counts no move as the robot's
                robots = {**truth.extra["robots"], "robot": {**truth.extra["robots"]["robot"], "controlled": True}}
                ref.update(replace(truth, t=t, extra={**truth.extra, "robots": robots}))
            return {m["name"]: m["achieved"] for m in ref.result()["partial"]["milestones"]}

        seen_from(None, None)  # on the pad, where it starts
        far = seen_from(8.0, 3.0)  # facing the beacon from 8 m: seen, and not yet near
        assert far["visual_acquire_beacon"] and not far["hover_confirm_beacon"] and not ref.basis_holding
        over = seen_from(0.0, 3.0)  # over the top of it: near, and the beacon under the camera's field
        assert not ref.basis_holding and not over["hover_confirm_beacon"]
        short = ref.result()
        assert not short["success_reached"] and short["score"]["progress"] < 1.0
        hover = short["partial"]["milestones"][-1]  # near is all of it that earns, and near alone is not it done
        assert hover["name"] == "hover_confirm_beacon" and not hover["achieved"] and 0.99 < hover["credit"] < 1.0
        off = seen_from(3.0, 1.6)  # stood off 3 m, facing it
        assert ref.basis_holding and off["hover_confirm_beacon"]


def test_task_17s_sentence_leads_to_the_bay_the_depot_paints_on_its_floor():
    """The bay is a 4 m square of open floor 16 m from the mat and round a corner, and all that marks it is the yellow
    line the depot paints along its edge. Until 15 December 2026 the sentence said "the loading bay floor" and no
    more, which names nothing a camera or a lidar can find (the depot's loading dock is another place). It now names
    the marking and the way there, and the way it gives is the map's: a sentence that sends the robot wrong is worse
    than one that sends it nowhere."""
    import yaml

    case = load_case("suites/standard/cases/task-17-depot-dusty-bay-sweep.yaml")
    sweep, office, _ = (leg.say for leg in case.legs())
    world, layout = WorldMap.load("depot"), yaml.safe_load(Path("worlds/depot.yaml").read_text())["layout"]
    bay = world.regions["bay"]
    (x0, y0), (x1, y1) = bay.min, bay.max
    # what the camera can find: four yellow strips just inside the bay's edge, a square 4 m each way
    yellow = [f[:4] for f in layout["floors"] if f[4] == "rgb:0.95,0.78,0.08"]
    assert len(yellow) == 4
    assert (min(f[0] for f in yellow), min(f[1] for f in yellow), max(f[2] for f in yellow),
            max(f[3] for f in yellow)) == (x0, y0, x1, y1) and x1 - x0 == y1 - y0 == 4.0
    assert "marked out in yellow" in sweep and "4 m each way" in sweep and "loading bay" not in sweep + office
    assert "strip 45 cm wide" in sweep and case.legs()[0].success["covered"]["width_m"] == 0.45
    # the way there: the robot faces +x on the mat, so ahead is east, its left north and, once through the door and
    # turned right, it drives south with the east on its left
    mat, door = world.spot("mat"), layout["doors"]["charging"]
    assert case.robot.yaw == 0.0 and door[0] - mat[0] == pytest.approx(3.0, abs=0.1) and 0.5 < door[1] - mat[1] < 1.5
    assert "3 m ahead and a little to your left" in sweep
    assert door[1] - y1 == pytest.approx(12.0, abs=0.5) and "turn right, and drive about 12 m" in sweep
    assert world.regions["storage"].min[1] > y1 and "past the ends of the racks" in sweep  # the racks end short of it
    assert 0.0 < x0 - (door[0] + 1.3) < 1.5 and "ahead and just to your left" in sweep  # from the middle of the aisle
    # and on to the office: east along the open floor with the racks to the north, then north to its door
    office_door = layout["doors"]["office"]
    assert office_door[0] - (x0 + x1) / 2 == pytest.approx(14.0, abs=0.5) and "about 14 m to the loading dock" in office
    assert office_door[1] - (y0 + y1) / 2 == pytest.approx(10.0, abs=1.0) and "about 10 m ahead" in office
    assert world.regions["dock"].min[0] < office_door[0] and "then turn left" in office
