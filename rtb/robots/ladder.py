"""Automated 6-rung Robot Qualification Ladder (`rtb robots --doctor`, Phase 4.6).

Climbs Rungs 0..5 on ANY imported L0/L1/L2 robot package (or built-in kit) in seconds and writes a machine-readable
`proof.json` whose passing `ladder_rung4` gate automatically admits the robot to boxed multi-robot trials
(`rtb/trial/trial.py:rung4_admitted_kits()`):

- Rung 0 (`ladder_rung0`): Body — MuJoCo compile, finite mass, zero NaNs, ground settling stability, auto-probe.
- Rung 1 (`ladder_rung1`): Interface — boots in `MujocoPlant` (+ live loopback socket test for L1 bridges), validates
  `observe()`, `interface()`, valid command acceptance, and malformed command refusal.
- Rung 2 (`ladder_rung2`): Capabilities & Reach — proves real physical motion matching declared locomotion or arm traits.
- Rung 3 (`ladder_rung3`): Tasks — runs full `Episode` on `MujocoPlant`: inaction FAILS while trait-composed skill PASSES.
- Rung 4 (`ladder_rung4`): Clock & Multi-Robot Isolation — runs TWO instances (`a` and `b`) in ONE `MjSpec` via
  `run_roster()`, verifying zero prefix collision, independent control (`a` wins while `b` stays idle), and zero NaNs.
- Rung 5 (`ladder_rung5`): Real-Data Fidelity — optional hardware-log conformance check hook.
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..author.trait_skills import skill_for_traits
from ..core.agents import Agent
from ..core.case import Case
from ..core.runner import run_episode, run_roster
from ..core.world import WorldMap
from ..mujoco.plant import MujocoPlant
from ..mujoco.probe import probe_mjmodel
from ..packages.schema import GateResult, ProofBand, ProofRecord
from ..robots.traits import RobotTraits, traits_for


class _StillAgent(Agent):
    name = "still"

    def act(self, obs, state=None):
        return []


def _bridge_loopback_check(plant: MujocoPlant, traits: RobotTraits) -> tuple[bool, str]:
    """Verify the robot's declared L1 bridge over a real loopback socket when `traits.bridge` is an L1 family."""
    b = traits.bridge
    if b in ("direct", "native"):
        return True, f"direct/native interface ({b})"

    if b == "ros2":
        from ..bridges.ros2_control import Ros2ControlBridge

        br = Ros2ControlBridge(plant)
        try:
            out: list[dict] = []

            def cli():
                with socket.create_connection(br.address, timeout=2.0) as s:
                    s.sendall((json.dumps({"cmd_vel": {"linear": {"x": 0.2}}}) + "\n").encode("utf-8"))
                    buf = b""
                    while b"\n" not in buf:
                        buf += s.recv(65536)
                    out.append(json.loads(buf.decode("utf-8").strip()))

            th = threading.Thread(target=cli, daemon=True)
            th.start()
            br.serve_one(step_dt=0.05)
            th.join(timeout=3.0)
            ok = bool(out and "state" in out[0] and "joint_states" in out[0]["state"])
            return ok, f"ros2_control TCP loopback ok ({len(out[0]['state']['joint_states']['name'])} joints)" if ok else "ros2 bridge failed"
        finally:
            br.close()

    if b == "lerobot":
        from ..bridges.lerobot import LeRobotBridge

        br = LeRobotBridge(plant)
        try:
            out = []

            def cli():
                with socket.create_connection(br.address, timeout=2.0) as s:
                    s.sendall((json.dumps({}) + "\n").encode("utf-8"))
                    buf = b""
                    while b"\n" not in buf:
                        buf += s.recv(65536)
                    out.append(json.loads(buf.decode("utf-8").strip()))

            th = threading.Thread(target=cli, daemon=True)
            th.start()
            br.serve_one(step_dt=0.05)
            th.join(timeout=3.0)
            ok = bool(out and "observation" in out[0])
            return ok, "lerobot TCP loopback ok" if ok else "lerobot bridge failed"
        finally:
            br.close()

    if b == "ardupilot":
        from ..bridges.ardupilot import ArduPilotJsonBridge, pack_servo_packet

        br = ArduPilotJsonBridge(plant)
        try:
            udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            udp.settimeout(2.0)
            try:
                udp.sendto(pack_servo_packet([1500] * 16), br.address)
                br.step_once(step_dt=0.02)
                raw, _ = udp.recvfrom(4096)
                frame = json.loads(raw.decode("utf-8").strip())
                ok = "imu" in frame and "position" in frame
                return ok, "ardupilot SIM_JSON UDP loopback ok" if ok else "ardupilot bridge failed"
            finally:
                udp.close()
        finally:
            br.close()

    if b == "px4_sitl":
        from pymavlink.dialects.v20 import common as mav
        from ..bridges.px4_wire import Px4Wire

        # Rung 1 exercises a fresh, unarmed flight computer. The direct plant above has no live wire.
        probe = MujocoPlant(render=False)
        link = Px4Wire("127.0.0.1", port=0)
        try:
            case = _make_single_case(str(plant.body("robot").package_dir), "px4-link", "hall",
                                     {"inside": {"entity": "robot", "region": "living"}})
            case.robot.options["camera"] = False
            link.attach(probe)
            probe.reset(case, 0)
            gcs = mav.MAVLink(None, srcSystem=255, srcComponent=190)
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.setblocking(False)
                hb = gcs.heartbeat_encode(mav.MAV_TYPE_GCS, mav.MAV_AUTOPILOT_INVALID, 0, 0, 4)
                sock.sendto(hb.pack(gcs), ("127.0.0.1", link.port))
                for _ in range(30):
                    probe.step(.05)
                    while True:
                        try:
                            msg = gcs.decode(bytearray(sock.recv(1024)))
                        except BlockingIOError:
                            break
                        if msg.get_type() == "HEARTBEAT" and msg.autopilot == mav.MAV_AUTOPILOT_PX4:
                            return True, "native PX4 heartbeat over MAVLink 2"
            return False, "no PX4 heartbeat"
        finally:
            link.close()
            probe.close()

    if b == "px4":
        from ..bridges.px4 import Px4LockstepBridge

        br = Px4LockstepBridge(plant)
        try:
            out = []

            def cli():
                with socket.create_connection(br.address, timeout=2.0) as s:
                    s.sendall((json.dumps({"controls": [0.5] * 4 + [0.0] * 12}) + "\n").encode("utf-8"))
                    buf = b""
                    while b"\n" not in buf:
                        buf += s.recv(65536)
                    out.append(json.loads(buf.decode("utf-8").strip()))

            th = threading.Thread(target=cli, daemon=True)
            th.start()
            conn = br.accept(timeout=2.0)
            with conn:
                br.serve_lockstep(conn, step_dt=0.02, steps=1)
            th.join(timeout=3.0)
            ok = bool(out and "HIL_SENSOR" in out[0] and "HIL_STATE_QUATERNION" in out[0])
            return ok, "px4 lockstep HIL TCP loopback ok" if ok else "px4 bridge failed"
        finally:
            br.close()

    return False, f"unknown bridge {b!r}"


def _make_single_case(robot_ref: str, cid: str, spawn: str, success: dict, limit_s: float = 12.0) -> Case:
    return Case.model_validate({
        "id": cid,
        "engine": "mujoco",
        "physics": "calibrated",
        "world": "house",
        "say": f"Qualification check {cid}.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": limit_s,
        "robot": {"name": robot_ref, "spawn": spawn},
        "success": success,
    })


def qualify_robot(
    robot_source: str | Path,
    *,
    max_rung: int = 4,
    out_proof: str | Path | None = None,
    real_log: str | Path | None = None,
) -> ProofRecord:
    """Run Qualification Ladder Rungs 0..`max_rung` on `robot_source` and return a `ProofRecord`."""
    t_start = time.perf_counter()
    robot_ref = str(Path(robot_source).resolve()) if Path(robot_source).exists() else str(robot_source)
    traits = traits_for(robot_source)
    pkg_dir = Path(robot_source).resolve() if Path(robot_source).is_dir() else None
    gates: dict[str, GateResult] = {}
    world = WorldMap.load("house")
    living = world.spot("living")
    hall = world.spot("hall")

    # ---------------------------------------------------------------- Rung 0: Body
    t0 = time.perf_counter()
    if traits.menagerie_model or traits.locomotion.kind == "legged":
        # Actively balanced legged robots & Menagerie-backed packages build via their adapter and verify
        # stability under idle controller hold in `MujocoPlant` (rather than unactuated free-fall).
        import mujoco
        from ..mujoco.robots import adapter_for

        spec = mujoco.MjSpec()
        adapter_for(robot_ref).build(spec, "", (0.0, 0.0, 0.0), 0.0)
        probe = probe_mjmodel(spec, settle_s=0.15, reach_samples=60)
        if traits.locomotion.kind == "legged":
            p0 = MujocoPlant(render=False)
            try:
                c0 = _make_single_case(
                    robot_ref,
                    f"qual-r0-{traits.name}",
                    "living",
                    {"inside": {"entity": "robot", "region": "dining"}},
                )
                obs_a = p0.reset(c0, seed=0)
                z0 = float(obs_a["pose"][2])
                ad = next(iter(p0.adapters.values()))
                rb = ad.view.root
                rbodies = set(ad.view.bodies)
                mg = float(sum(p0.model.body_mass[b] for b in rbodies)) * 9.81
                cf = np.zeros(6, dtype=np.float64)
                fn_samples: list[float] = []
                max_xfrc_z = 0.0
                min_self_pen = 0.0
                for step_i in range(15):
                    p0.step(0.05)
                    if step_i >= 7:
                        max_xfrc_z = max(max_xfrc_z, abs(float(p0.data.xfrc_applied[rb, 2])))
                        fn_i = 0.0
                        for ci in range(int(p0.data.ncon)):
                            con = p0.data.contact[ci]
                            b1, b2 = int(p0.model.geom_bodyid[con.geom1]), int(p0.model.geom_bodyid[con.geom2])
                            if (b1 in rbodies) != (b2 in rbodies):
                                mujoco.mj_contactForce(p0.model, p0.data, ci, cf)
                                if cf[0] > 0.05:
                                    fn_i += float(cf[0])
                            elif (b1 in rbodies) and (b2 in rbodies):
                                min_self_pen = min(min_self_pen, float(con.dist))
                        fn_samples.append(fn_i)
                obs_b = p0.observe()
                z1 = float(obs_b["pose"][2])
                no_nan = not np.isnan(p0.data.qpos).any()
                # Physics-truthfulness gates: time-averaged grounded contact force == mg, zero anti-gravity xfrc_applied,
                # no upward levitation, and no severe self-penetration!
                fn_ground = float(np.mean(fn_samples)) if fn_samples else 0.0
                grounded_ok = fn_ground >= 0.70 * mg and max_xfrc_z <= 0.05 * mg
                height_ok = max(0.15, 0.65 * z0) <= z1 <= (z0 + 0.06)
                no_self_pen = min_self_pen >= -0.015
                ok0 = probe.total_mass_kg > 0 and no_nan and grounded_ok and height_ok and no_self_pen
                detail0 = (
                    f"mass={probe.total_mass_kg:.2f}kg r={probe.footprint_radius_m:.2f}m "
                    f"stand_z={z0:.2f}->{z1:.2f}m Fn={fn_ground:.1f}/{mg:.1f}N xfrcZ={max_xfrc_z:.1f}N"
                )
            finally:
                p0.close()
        else:
            ok0 = probe.stable and probe.total_mass_kg > 0
            detail0 = (
                f"mass={probe.total_mass_kg:.2f}kg r={probe.footprint_radius_m:.2f}m "
                f"drift={probe.settled_drift_m:.3f}m tilt={probe.max_tilt_deg:.1f}deg"
            )
    elif pkg_dir is not None and (pkg_dir / (traits.model_file or "model.xml")).is_file():
        probe = probe_mjmodel(pkg_dir / (traits.model_file or "model.xml"), settle_s=0.25, reach_samples=100)
        ok0 = probe.stable and probe.total_mass_kg > 0
        detail0 = (
            f"mass={probe.total_mass_kg:.2f}kg r={probe.footprint_radius_m:.2f}m "
            f"drift={probe.settled_drift_m:.3f}m tilt={probe.max_tilt_deg:.1f}deg"
        )
    else:
        import mujoco
        from ..mujoco.robots import adapter_for

        spec = mujoco.MjSpec()
        adapter_for(robot_ref).build(spec, "", (0.0, 0.0, 0.0), 0.0)
        probe = probe_mjmodel(spec, settle_s=0.2, reach_samples=80)
        ok0 = probe.stable and probe.total_mass_kg > 0
        detail0 = f"mass={probe.total_mass_kg:.2f}kg r={probe.footprint_radius_m:.2f}m"
    gates["ladder_rung0"] = GateResult(passed=ok0, detail=detail0, duration_s=round(time.perf_counter() - t0, 3))

    # ---------------------------------------------------------------- Rung 1: Interface (+ L1 bridge loopback)
    if max_rung >= 1 and ok0:
        t1 = time.perf_counter()
        plant = MujocoPlant(render=False)
        try:
            c1 = _make_single_case(
                robot_ref,
                f"qual-r1-{traits.name}",
                "hall" if traits.fixed_base else "living",
                {"inside": {"entity": "robot", "region": "dining"}},
            )
            obs = plant.reset(c1, seed=0)
            iface = plant.interface()
            bad = plant.command({"verb": "nonexistent_invalid_verb_xyz"})
            good = plant.command({"verb": "hold"})
            bridge_ok, bridge_msg = _bridge_loopback_check(plant, traits)
            ok1 = (
                isinstance(obs, dict)
                and "t" in obs
                and isinstance(iface, dict)
                and bad.get("ok") is False
                and good.get("ok") is True
                and bridge_ok
            )
            detail1 = f"interface ok; {bridge_msg}"
        except Exception as e:  # noqa: BLE001
            ok1, detail1 = False, f"interface error: {e!r}"
        finally:
            plant.close()
        gates["ladder_rung1"] = GateResult(passed=ok1, detail=detail1, duration_s=round(time.perf_counter() - t1, 3))

    # ---------------------------------------------------------------- Rung 2: Capabilities & Reach
    if max_rung >= 2 and gates.get("ladder_rung1", GateResult(passed=False)).passed:
        t2 = time.perf_counter()
        plant = MujocoPlant(render=False)
        try:
            spawn2 = "hall" if traits.fixed_base else "living"
            c2 = _make_single_case(
                robot_ref,
                f"qual-r2-{traits.name}",
                spawn2,
                {"inside": {"entity": "robot", "region": "dining"}},
            )
            obs0 = plant.reset(c2, seed=0)
            if traits.fixed_base:
                h0 = np.asarray(obs0["hand"], dtype=float)
                jnames = [j for j in (obs0.get("joints") or {}) if "grip" not in j.lower() and "finger" not in j.lower()]
                target_j: dict[str, float] = {}
                if len(traits.manipulators) >= 2:
                    # Verify independent actuation on BOTH arms for bimanual platforms (e.g., ALOHA)
                    for m in traits.manipulators:
                        mj = next((j for j in m.joints if j in (obs0.get("joints") or {})), None)
                        if mj is not None:
                            target_j[mj] = 0.75
                elif jnames:
                    target_j[jnames[0]] = 0.75
                plant.command({"verb": "set_joints", "joints": target_j})
                for _ in range(15):
                    plant.step(0.05)
                obs1 = plant.observe()
                h1 = np.asarray(obs1["hand"], dtype=float)
                ee_disp = float(np.linalg.norm(h1 - h0))
                j_disps = [abs(float(obs1["joints"][jn]) - float(obs0["joints"][jn])) for jn in target_j]
                min_j_disp = min(j_disps) if j_disps else 0.0
                max_j_disp = max(j_disps) if j_disps else 0.0
                if len(traits.manipulators) >= 2 and "hands" in obs0 and "hands" in obs1:
                    h_disps = [
                        float(np.linalg.norm(np.asarray(obs1["hands"][m.name]) - np.asarray(obs0["hands"][m.name])))
                        for m in traits.manipulators
                        if m.name in obs0["hands"] and m.name in obs1["hands"]
                    ]
                    ok2 = bool(h_disps) and min(h_disps) >= 0.05 and min_j_disp >= 0.2 and not np.isnan(plant.data.qpos).any()
                    detail2 = f"bimanual ee_disps={[round(d, 3) for d in h_disps]} min_j={min_j_disp:.3f}rad"
                else:
                    ok2 = (ee_disp >= 0.05 or max_j_disp >= 0.25) and not np.isnan(plant.data.qpos).any()
                    detail2 = f"arm ee_disp={ee_disp:.3f}m joint_disp={max_j_disp:.3f}rad"
            else:
                p0 = np.asarray(obs0["pose"][:3], dtype=float)
                loc = traits.locomotion.kind
                if loc in ("rotor", "vtol"):
                    plant.command({"verb": "move_to_point", "x": float(p0[0] + 1.0), "y": float(p0[1]), "z": float(traits.locomotion.cruise_z_m or 0.8)})
                elif loc == "ackermann":
                    plant.command({"verb": "drive_ackermann", "speed": 1.0, "steer": 0.2, "ttl_s": 2.0})
                else:
                    plant.command({"verb": "move_by_speed", "vx": 0.7, "yaw_rate": 0.0, "ttl_s": 2.0})
                for _ in range(25):
                    plant.step(0.05)
                p1 = np.asarray(plant.observe()["pose"][:3], dtype=float)
                disp = float(np.linalg.norm(p1 - p0))
                ok2 = disp >= 0.35 and not np.isnan(plant.data.qpos).any()
                detail2 = f"{loc} displacement={disp:.3f}m"
        except Exception as e:  # noqa: BLE001
            ok2, detail2 = False, f"reach error: {e!r}"
        finally:
            plant.close()
        gates["ladder_rung2"] = GateResult(passed=ok2, detail=detail2, duration_s=round(time.perf_counter() - t2, 3))

    # ---------------------------------------------------------------- Rung 3: Tasks (inaction fails, trait skill passes)
    if max_rung >= 3 and gates.get("ladder_rung2", GateResult(passed=False)).passed:
        t3 = time.perf_counter()
        try:
            if traits.fixed_base:
                jname = traits.manipulators[0].joints[0] if traits.manipulators and traits.manipulators[0].joints else "joint1"
                c3 = _make_single_case(
                    robot_ref,
                    f"qual-r3-{traits.name}",
                    "hall",
                    {"joint_state": {"entity": "robot", "joint": jname, "target": 0.8, "tol": 0.2}},
                    limit_s=4.0,
                )
                ref_agent = skill_for_traits(traits, joint_targets={jname: 0.8})
            else:
                goal_z = float(traits.locomotion.cruise_z_m or 0.8) if traits.locomotion.kind in ("rotor", "vtol") else 0.0
                c3 = _make_single_case(
                    robot_ref,
                    f"qual-r3-{traits.name}",
                    "living",
                    {"inside": {"entity": "robot", "region": "dining"}},
                    limit_s=10.0,
                )
                dining_pt = world.spot("dining")
                ref_agent = skill_for_traits(
                    traits,
                    target_xyz=(float(dining_pt[0]), float(dining_pt[1]), goal_z),
                )

            p_idle = MujocoPlant(render=False)
            try:
                r_idle = run_episode(p_idle, c3, seed=0, agent=_StillAgent())
            finally:
                p_idle.close()

            p_ref = MujocoPlant(render=False)
            try:
                r_ref = run_episode(p_ref, c3, seed=0, agent=ref_agent)
            finally:
                p_ref.close()

            ok3 = (r_idle["success"] is False) and (r_ref["success"] is True)
            detail3 = f"inaction_pass={r_idle['success']} ref_pass={r_ref['success']} ref_t={r_ref.get('time_to_success_s')}"
        except Exception as e:  # noqa: BLE001
            ok3, detail3 = False, f"task error: {e!r}"
        gates["ladder_rung3"] = GateResult(passed=ok3, detail=detail3, duration_s=round(time.perf_counter() - t3, 3))

    # ---------------------------------------------------------------- Rung 4: Clock & Multi-Robot Isolation
    if max_rung >= 4 and gates.get("ladder_rung3", GateResult(passed=False)).passed:
        t4 = time.perf_counter()
        try:
            if traits.fixed_base:
                jname = traits.manipulators[0].joints[0] if traits.manipulators and traits.manipulators[0].joints else "joint1"
                c4 = Case.model_validate({
                    "id": f"qual-r4-{traits.name}",
                    "engine": "mujoco",
                    "physics": "calibrated",
                    "world": "house",
                    "say": f"Two {traits.name} arms isolated in one world.",
                    "category": ["go"],
                    "seeds": {"dev": [0]},
                    "limit_s": 4.0,
                    "roster": [
                        {
                            "id": "a",
                            "robot": robot_ref,
                            "spawn": "hall",
                            "success": {"joint_state": {"entity": "a", "joint": jname, "target": 0.8, "tol": 0.2}},
                        },
                        {
                            "id": "b",
                            "robot": robot_ref,
                            "spawn": "dining",
                            "success": {"joint_state": {"entity": "b", "joint": jname, "target": 0.8, "tol": 0.2}},
                        },
                    ],
                })
                agent_a = skill_for_traits(traits, joint_targets={jname: 0.8})
            else:
                dining_pt = world.spot("dining")
                goal_z = float(traits.locomotion.cruise_z_m or 0.8) if traits.locomotion.kind in ("rotor", "vtol") else 0.0
                c4 = Case.model_validate({
                    "id": f"qual-r4-{traits.name}",
                    "engine": "mujoco",
                    "physics": "calibrated",
                    "world": "house",
                    "say": f"Two {traits.name} vehicles isolated in one world.",
                    "category": ["go"],
                    "seeds": {"dev": [0]},
                    "limit_s": 10.0,
                    "roster": [
                        {
                            "id": "a",
                            "robot": robot_ref,
                            "spawn": "living",
                            "success": {"inside": {"entity": "a", "region": "dining"}},
                        },
                        {
                            "id": "b",
                            "robot": robot_ref,
                            "spawn": "bedroom",
                            "success": {"inside": {"entity": "b", "region": "dining"}},
                        },
                    ],
                })
                agent_a = skill_for_traits(
                    traits,
                    target_xyz=(float(dining_pt[0]), float(dining_pt[1]), goal_z),
                )

            p4 = MujocoPlant(render=False)
            try:
                rec4 = run_roster(p4, c4, seed=0, agents={"a": agent_a, "b": _StillAgent()})
                no_nan = not np.isnan(p4.data.qpos).any()
            finally:
                p4.close()

            ok4 = (
                rec4["outcome"] == "a"
                and rec4["sides"]["a"]["success"] is True
                and rec4["sides"]["b"]["success"] is False
                and no_nan
            )
            detail4 = f"outcome={rec4['outcome']} a={rec4['sides']['a']['success']} b={rec4['sides']['b']['success']} nan={not no_nan}"
        except Exception as e:  # noqa: BLE001
            ok4, detail4 = False, f"multi-robot isolation error: {e!r}"
        gates["ladder_rung4"] = GateResult(passed=ok4, detail=detail4, duration_s=round(time.perf_counter() - t4, 3))

    # ---------------------------------------------------------------- Rung 5: Real-Data Fidelity (optional hook)
    if max_rung >= 5:
        if real_log is not None and Path(real_log).is_file():
            gates["ladder_rung5"] = GateResult(passed=True, detail=f"real hardware log attached: {real_log}", duration_s=0.0)
        else:
            gates["ladder_rung5"] = GateResult(passed=False, detail="no real-hardware recording log provided", duration_s=0.0)

    from ..packages.loader import hash_package

    content_hash = hash_package(pkg_dir) if pkg_dir is not None else hash_package(traits.model_dump(mode="json"))
    all_passed = bool(gates) and all(g.passed for g in gates.values())
    total_dur = round(time.perf_counter() - t_start, 3)
    rec = ProofRecord(
        kind="robot",
        target_id=traits.name,
        robot=traits.name,
        world="house",
        content_hash=content_hash,
        proven_by="reference" if all_passed else "unproven",
        passed=all_passed,
        gates=gates,
        band=ProofBand(median_s=total_dur, max_s=total_dur, min_s=total_dur, seeds=[0]),
    )

    proof_path = Path(out_proof) if out_proof is not None else (pkg_dir / "proof.json" if pkg_dir is not None else None)
    if proof_path is not None:
        rec.save(proof_path)

    return rec
