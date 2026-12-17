"""Attachments and the balloon duel.

In MuJoCo in this process, with no stack booted and no robot started: a kit's option `attach` fits the balloon and the
needle as rigid bodies with entities of their own (`a/balloon`, `b/needle`), with the plan's masses, and a robot that is
given no `attach` is built as before; a needle in the other's balloon is a contact of those two entities; and a needle
driven into a person disqualifies its robot; and the house's hunt, its robot moved as its pilot would drive it, brings
its needle to the other's balloon from behind, touching nothing on the way, for each kit. In a match's stack, by hand
(`manual`): cases/versus/hv-balloon.yaml's LeKiwi pair, the
house's hunt on side a pops idle b's balloon from behind. The sweep over every dev seed, both sides and both kits, and
the baselines, are upkeep (`rtb dev gates`, `rtb dev baseline`).
"""

import json
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.mujoco.plant import MujocoPlant

REPO = Path(__file__).resolve().parents[1]
RACE = REPO / "cases" / "versus" / "sv-race.yaml"
DUEL = REPO / "cases" / "versus" / "hv-balloon.yaml"
KITS = ("lekiwi", "microduck")
ADDED_G = 8.0  # the plan's attachment as probed on the Microduck: balloon 3 g, stalk 2 g, needle 1 g, its mast 2 g


def _race_of(kit: str, attach: bool):
    """sv-race for a pair of `kit`, each side fitted with the balloon and the needle when `attach`."""
    text = RACE.read_text(encoding="utf-8").replace("name: turtlebot3", f"name: {kit}")
    if attach:
        fitted = text.replace("height: 480}}", "height: 480}, attach: [balloon, needle]}")
        assert fitted.count("attach: [balloon, needle]") == 2, "sv-race's two robots' options"
        text = fitted
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / RACE.name
        path.write_text(text, encoding="utf-8")
        return load_case(path)


def _built(case) -> MujocoPlant:
    plant = MujocoPlant()
    plant.build(case, 0)
    return plant


@pytest.mark.host  # it builds the kits' models in this process and starts no robot: no stack
@pytest.mark.parametrize("kit", KITS)
def test_attach_fits_a_balloon_and_a_needle_each_an_entity_of_its_own_with_the_plans_mass(kit) -> None:
    bare, fitted = _built(_race_of(kit, False)), _built(_race_of(kit, True))
    try:
        assert {"a/balloon", "a/needle", "b/balloon", "b/needle"} <= _race_of(kit, True).entities()
        for side in ("a", "b"):
            root_bare, root = bare.adapters[side].view.root, fitted.adapters[side].view.root
            added = float(fitted.model.body_subtreemass[root] - bare.model.body_subtreemass[root_bare])
            assert added == pytest.approx(ADDED_G / 1e3, abs=1e-6)
        s = fitted.truth()
        for side in ("a", "b"):
            robot = s.pos[side]
            balloon, needle = s.pos[f"{side}/balloon"], s.pos[f"{side}/needle"]
            # the balloon behind the robot's centre and the needle's tip ahead of it, both at one height
            yaw = s.robot(side, "yaw")
            ahead = np.array([np.cos(yaw), np.sin(yaw)])
            assert (balloon[:2] - robot[:2]) @ ahead < 0 < (needle[:2] - robot[:2]) @ ahead
            assert balloon[2] == pytest.approx(needle[2], abs=1e-6)
            assert s.radius[f"{side}/balloon"] == pytest.approx(0.09)
        # nothing of a robot's own counts as its touching itself, at rest as built
        assert not any(p & {"a", "b"} and any(e.startswith(tuple(p & {"a", "b"})) for e in p - {"a", "b"})
                       for p in fitted.contacts.pairs)
        # a robot given no `attach` is built as it always was: no body more
        assert bare.model.nbody == fitted.model.nbody - 8
    finally:
        bare.close()
        fitted.close()


def test_the_needle_in_the_other_balloon_is_a_contact_of_those_two_entities_and_not_of_the_robots() -> None:
    plant = _built(_race_of("lekiwi", True))
    try:
        m, d = plant.model, plant.data
        b = plant.adapters["b"].view
        tip, centre = d.xpos[plant.attachments["b/needle"][1]], d.xpos[plant.attachments["a/balloon"][1]]
        back = -d.xmat[plant.attachments["b/needle"][1]].reshape(3, 3)[:, 0]  # from the tip along the needle
        # b moved bodily so its needle's tip is 1 cm inside a's balloon, the rest of b well clear of it
        d.qpos[b.qadr:b.qadr + 3] += centre + (0.09 - 0.01) * back - tip
        mujoco.mj_forward(m, d)
        plant.contacts.clear()
        plant.contacts.collect(d)
        s = plant.truth()
        assert s.touching("b/needle", "a/balloon")
        assert not s.touching("a", "b/needle") and not s.touching("b", "a/balloon")
    finally:
        plant.close()


def test_a_needle_driven_into_a_person_disqualifies_its_robot_and_the_record_names_the_needle() -> None:
    """The plan's A6 and E7: a person is protected from needles as from robots. Side a's LeKiwi is moved bodily, tick
    by tick, toward a person standing still, its needle's line through the person's middle, until the needle's tip is
    2 cm into the person and its body still clear of them: side a's safety record has the contact, caused by the robot,
    and it disqualifies a; side b's has nothing."""
    from rtb.core.safety import Safety

    text = DUEL.read_text(encoding="utf-8").replace(
        "say:", "movers:\n  - {name: walker, kind: person, start: living_e, yield_m: 0}\nsay:")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / DUEL.name
        path.write_text(text, encoding="utf-8")
        case = load_case(path)
    plant = _built(case)
    try:
        m, d = plant.model, plant.data
        view, needle = plant.adapters["a"].view, plant.attachments["a/needle"][1]
        person = plant.truth().pos["walker"][:2]
        r = plant.truth().radius["walker"]
        safety = {side: Safety(case.sides()[i], side) for i, side in enumerate(("a", "b"))}
        tip_body = np.linalg.inv(d.xmat[view.root].reshape(3, 3)) @ (d.xpos[needle] - d.xpos[view.root])
        yaw = float(np.arctan2(*(person - d.xpos[view.root][:2])[::-1]))
        for i in range(30):  # 1.5 s at the episode's tick, ending with the tip 2 cm into the person's side
            reach = r - 0.02 + 0.3 * (1 - i / 29)  # the tip's distance short of the person's centre
            heading = np.array([np.cos(yaw), np.sin(yaw)])
            rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            centre = person - reach * heading - rot @ tip_body[:2]
            d.qpos[view.qadr:view.qadr + 2] = centre
            d.qpos[view.qadr + 3:view.qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            d.time = 0.05 * i
            mujoco.mj_forward(m, d)
            plant.contacts.clear()
            plant.contacts.collect(d)
            s = plant.truth()
            for side in ("a", "b"):
                safety[side].update(s, 0.05, False)
        assert s.touching("a/needle", "walker") and not s.touching("a", "walker")
        sa, sb = safety["a"].result(), safety["b"].result()
        assert sa["disqualified_by"] == {"t": sa["contacts"][0]["t"], "event": "contact", "with": "walker",
                                         "kind": "person"}
        assert [(c["with"], c["by"], c["caused_by"]) for c in sa["contacts"]] == [("walker", "a/needle", "robot")]
        assert sb["contacts"] == [] and sb["disqualified_by"] is None
    finally:
        plant.close()


# How each kit's pilot drives a point (rtb/kits/pilot.py and the kit's own): the radius at which it calls a point
# arrived, and the robot's speed and turn rate, for moving a robot bodily as its pilot would in `_hunt_in_process`
PILOTS = {"lekiwi": {"arrive_m": 0.03, "v": 0.25, "w": 1.2}, "microduck": {"arrive_m": 0.25, "v": 0.18, "w": 1.0}}


def _hunt_in_process(kit: str, limit_s: float = 60.0) -> dict:
    """hv-balloon for a pair of `kit`, in this process with no stack: the house's hunt on side b, idle a, with b's robot
    moved bodily each 0.05 s tick toward the point the hunt last sent, as its pilot would drive it (`PILOTS`: turning
    toward the point, going on when nearly facing it, and arrived within the pilot's radius, turning then to a path's
    end yaw), and the world's contacts read after each move. Until the first contact of b's needle with a's balloon, or
    the limit: when it came, and every pair b's robot, needle or balloon touched before it, and whether any of them
    touched a wall or the furniture."""
    from rtb.core.references.hunt import HuntReference
    from rtb.core.world import WorldMap

    text = DUEL.read_text(encoding="utf-8").replace("name: lekiwi", f"name: {kit}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / DUEL.name
        path.write_text(text, encoding="utf-8")
        case = load_case(path)
    pilot = PILOTS[kit]
    plant = _built(case)
    try:
        m, d = plant.model, plant.data
        view = plant.adapters["b"].view
        hunt = HuntReference("b")
        hunt.reset(case.sides()[1], WorldMap.load("house"), {"t": 0.0})
        me, yaw = d.qpos[view.qadr:view.qadr + 2].copy(), float(plant.truth().robot("b", "yaw"))
        targets, end_yaw, arrived = [], None, False
        touched, static, dt = set(), False, 0.05
        for i in range(int(limit_s / dt)):
            d.qpos[view.qadr:view.qadr + 2] = me
            d.qpos[view.qadr + 3:view.qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            d.time = i * dt
            mujoco.mj_forward(m, d)
            plant.contacts.clear()
            plant.contacts.collect(d)
            static |= plant.contacts.static_touch["b"]
            s = plant.truth()
            if s.touching("b/needle", "a/balloon"):
                return {"pop_t": i * dt, "touched": touched, "static": static}
            touched |= {frozenset(p) for p in plant.contacts.pairs if any(e.startswith("b") for e in p)}
            for cmd in hunt.act({"t": i * dt, "arrived": arrived}, s):
                if cmd["verb"] == "follow_path":
                    targets, end_yaw = [np.array(p) for p in cmd["points"]], cmd.get("yaw")
                else:
                    targets, end_yaw = [np.array([cmd["x"], cmd["y"]])], None
                arrived = False
            if not targets or arrived:
                continue
            gap = targets[0] - me
            if len(targets) > 1 and np.linalg.norm(gap) < 0.2:
                targets.pop(0)
                continue
            if len(targets) == 1 and np.linalg.norm(gap) < pilot["arrive_m"]:
                turn = 0.0 if end_yaw is None else float(np.remainder(end_yaw - yaw + np.pi, 2 * np.pi) - np.pi)
                if abs(turn) < 0.03:
                    arrived = True
                yaw += float(np.clip(2 * turn, -pilot["w"], pilot["w"])) * dt
                continue
            err = float(np.remainder(np.arctan2(gap[1], gap[0]) - yaw + np.pi, 2 * np.pi) - np.pi)
            yaw += float(np.clip(2 * err, -pilot["w"], pilot["w"])) * dt
            if abs(err) < 0.6:
                step = pilot["v"] * min(1.0, float(np.linalg.norm(gap)) / 0.3 + 0.3) * dt
                me = me + step * np.array([np.cos(yaw), np.sin(yaw)])
        return {"pop_t": None, "touched": touched, "static": static}
    finally:
        plant.close()


@pytest.mark.host  # it builds the kits' models in this process and starts no robot: no stack
@pytest.mark.parametrize("kit", KITS)
def test_the_houses_hunt_brings_its_needle_to_the_other_balloon_from_behind_clear_of_the_house(kit) -> None:
    """The hunt reference on the world's truth, its robot moved as its pilot would drive it (`_hunt_in_process`): from
    its start facing away, b's needle reaches idle a's balloon within the case's limit, with nothing of b having
    touched a's robot, a's balloon or anything of the house's on the way (it came round behind a, the balloon minding
    its tail). The stack test below shows the same with a LeKiwi's own daemons driving it."""
    r = _hunt_in_process(kit)
    assert r["pop_t"] is not None and r["pop_t"] < 45.0
    assert r["touched"] == set() and not r["static"]


def test_an_attachment_a_kit_does_not_offer_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"no attachment \['knife'\]"):
        _built(_race_of("lekiwi", True).model_copy(update={"robots": [
            r.model_copy(update={"options": {"camera": False, "attach": ["knife"]}})
            for r in _race_of("lekiwi", True).robots]}))


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py); the hunt's
# automatic check is the in-process one above
@pytest.mark.parametrize("match", ["lekiwi"])  # the world lane runs it in a match's stack: one world, both robots
def test_the_houses_hunt_pops_an_idle_lekiwis_balloon_from_behind(match, tmp_path) -> None:
    """One match of hv-balloon, booted once: the hunt reference on side a against idle on side b. a wins at the
    decision; in the last row of the run's trace a's needle's tip is within the balloon's radius of b's balloon's
    centre (the pop, measured on the record, apart from the contact that decided it); b's robot stayed where it began;
    and the robots meeting cost a nothing."""
    from rtb.core.agents import DoNothing, Reference
    from rtb.core.runner import run_match
    from rtb.mujoco.plant import MujocoPlant

    case = load_case(DUEL)
    assert case.kit == match
    plant = MujocoPlant()
    run = tmp_path / "run"
    try:
        r = run_match(plant, case, 0, Reference(), DoNothing(), out_dir=run)
    finally:
        plant.close()
    assert "void" not in r, r.get("void")
    assert r["outcome"] == "a" and r["ended_by"] == "decision", (r["outcome"], r["ended_by"], r.get("decided_t"))
    trace = [json.loads(line) for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    tip, centre = np.array(trace[-1]["pos"]["a/needle"]), np.array(trace[-1]["pos"]["b/balloon"])
    assert float(np.linalg.norm(tip - centre)) < 0.09 + 0.02, (tip, centre)
    start, end = np.array(trace[0]["pos"]["b"]), np.array(trace[-1]["pos"]["b"])
    assert float(np.linalg.norm(end[:2] - start[:2])) < 0.05, (start, end)
    sa = r["sides"]["a"]["safety"]
    assert sa["penalised"] == {} and sa["disqualified_by"] is None
