"""`rtb robots doctor PACKAGE`: whether a robot that is data works. Its body stands, it takes a command and refuses
nonsense, and it does a small task that an idle twin does not. It writes the package's `proof.json`."""

from __future__ import annotations

import time
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np

from ..core.agents import AutoAgent, DoNothing
from ..core.case import Case
from ..robots import imported_robot_dir
from ..core.proofs import GateResult, ProofRecord, hash_package
from ..core.runner import run_roster
from ..exits import Refused
from ..mujoco.plant import MujocoPlant
from ..robots.traits import RobotTraits, traits_for


def _case(robot: str, traits: RobotTraits) -> Case:
    """Two of it in the house, each to go to the dining room or, bolted down, to bend each arm."""
    if traits.fixed_base:
        joints = [arm.joints[0] for arm in traits.manipulators if arm.joints] or ["joint1"]
        goal = lambda me: {"all": [{"joint_state": {"entity": me, "joint": j, "target": 0.8, "tol": 0.2}} for j in joints]}
        spawns, limit_s = ("hall", "dining"), 4.0
    else:
        goal = lambda me: {"inside": {"entity": me, "region": "dining"}}
        spawns, limit_s = ("living", "bedroom"), 10.0
    return Case.model_validate({
        "id": f"doctor-{traits.name}", "engine": "mujoco", "world": "house",
        "say": "Two alike in one world.", "category": ["go"], "seeds": {"dev": [0]}, "limit_s": limit_s,
        "roster": [{"id": me, "robot": robot, "spawn": spawn, "success": goal(me)} for me, spawn in zip("ab", spawns)],
    })


def _stands(plant: MujocoPlant, traits: RobotTraits) -> tuple[bool, str]:
    """Left alone, it stays up: nothing but the floor carries it, and it does not sink into itself."""
    m, d, body = plant.model, plant.data, plant.body("a").view
    mine = set(body.bodies)
    weight = 9.81 * float(sum(m.body_mass[b] for b in mine))
    z0, carried, held_up, overlap, force = float(body.pos()[2]), [], 0.0, 0.0, np.zeros(6)
    for tick in range(15):
        plant.step(0.05)
        if tick < 7:
            continue
        held_up, on_floor = max(held_up, abs(float(d.xfrc_applied[body.root, 2]))), 0.0
        for i in range(d.ncon):
            contact = d.contact[i]
            inside = [int(m.geom_bodyid[g]) in mine for g in (contact.geom1, contact.geom2)]
            if all(inside):
                overlap = min(overlap, float(contact.dist))
            elif any(inside):
                mujoco.mj_contactForce(m, d, i, force)
                on_floor += max(0.0, float(force[0]))
        carried.append(on_floor)
    z1, share = float(body.pos()[2]), float(np.mean(carried)) / weight
    ok = weight > 0 and bool(np.isfinite(d.qpos).all()) and z0 - 0.1 - 0.35 * abs(z0) <= z1 <= z0 + 0.06
    if traits.locomotion.kind == "legged":  # the one body a kit's code could hold up by a hidden hand
        ok = ok and share >= 0.7 and held_up <= 0.05 * weight and overlap >= -0.015
    return ok, f"{weight / 9.81:.2f} kg, root {z0:.2f} -> {z1:.2f} m, the floor carries {share:.0%}"


def _takes_commands(plant: MujocoPlant) -> tuple[bool, str]:
    bad, good = plant.command({"verb": "no_such_verb"}, "a"), plant.command({"verb": "hold"}, "a")
    return bad.get("ok") is False and good.get("ok") is True, f"hold: {good}; no_such_verb: {bad}"


def doctor(package: str | Path, *, out: str | Path | None = None) -> ProofRecord:
    folder = Path(package) if (Path(package) / "traits.yaml").is_file() else imported_robot_dir(str(package))
    if folder is None:
        raise Refused(f"{package} is no robot package: a folder with a traits.yaml, as `rtb robots import` writes one")
    folder = folder.resolve()
    traits = traits_for(folder)
    case = _case(str(folder), traits)

    def task():
        with closing(MujocoPlant(render=False)) as plant:
            record = run_roster(plant, case, seed=0, agents={"a": AutoAgent(), "b": DoNothing()})
        sides = {me: bool(side["success"]) for me, side in record["sides"].items()}
        return record["outcome"] == "a" and sides == {"a": True, "b": False}, f"driven {sides['a']}, idle {sides['b']}"

    gates = {}
    with closing(MujocoPlant(render=False)) as plant:
        plant.reset(case, 0)
        for name, check in (("body", lambda: _stands(plant, traits)), ("commands", lambda: _takes_commands(plant)), ("task", task)):
            began = time.perf_counter()
            passed, detail = check()
            gates[name] = GateResult(passed=passed, detail=detail, duration_s=round(time.perf_counter() - began, 3))
    passed = all(gate.passed for gate in gates.values())
    record = ProofRecord(kind="robot", target_id=traits.name, robot=traits.name, world="house", content_hash=hash_package(folder),
                         proven_by="reference" if passed else "unproven", passed=passed, gates=gates)
    record.save(Path(out) if out else folder / "proof.json")
    return record
