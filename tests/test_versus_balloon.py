"""Attachments and the balloon duel (cases/versus/hv-balloon.yaml): a kit's option `attach` fits the balloon and the
needle, each with an entity of its own (`a/balloon`, `b/needle`). In MuJoCo in this process, no robot started; the
house's hunt in a match's stack is a `manual` test."""

import json
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from rtb.core.agents import DoNothing, Reference
from rtb.core.case import Case, load_case
from rtb.core.references.hunt import HuntReference
from rtb.core.runner import run_match
from rtb.core.safety import Safety
from rtb.core.world import WorldMap
from rtb.mujoco.plant import MujocoPlant

REPO = Path(__file__).resolve().parents[1]
RACE = REPO / "cases" / "versus" / "sv-race.yaml"
DUEL = REPO / "cases" / "versus" / "hv-balloon.yaml"
KITS = ("lekiwi", "microduck")
ADDED_G = 8.0  # balloon 3 g, stalk 2 g, needle 1 g, its mast 2 g


def _case(base: Path, *changes: tuple[str, str]) -> Case:
    """`base` with each change's (old, new) made to its text."""
    text = base.read_text(encoding="utf-8")
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    return Case.model_validate(yaml.safe_load(text))


def _race_of(kit: str, attach: str = "") -> Case:
    """sv-race for a pair of `kit`, each side with the option `attach` when it is given."""
    fitted = [("height: 480}}", f"height: 480}}, attach: {attach}}}")] if attach else []
    return _case(RACE, ("name: lekiwi", f"name: {kit}"), *fitted)


@contextmanager
def _built(case: Case):
    plant = MujocoPlant()
    try:
        plant.build(case, 0)
        yield plant
    finally:
        plant.close()


def _put(plant: MujocoPlant, side: str, xy, yaw: float, t: float):
    """`side`'s robot moved bodily to `xy` facing `yaw` at `t`, the contacts read there: the world's truth then."""
    d, view = plant.data, plant.adapters[side].view
    d.qpos[view.qadr:view.qadr + 2] = xy
    d.qpos[view.qadr + 3:view.qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.time = t
    mujoco.mj_forward(plant.model, d)
    plant.contacts.clear()
    plant.contacts.collect(d)
    return plant.truth()


def _turn(to: float, yaw: float) -> float:
    return float(np.remainder(to - yaw + np.pi, 2 * np.pi) - np.pi)


@pytest.mark.host  # it builds the kits' models in this process and starts no robot: no stack
@pytest.mark.parametrize("kit", KITS)
def test_attach_fits_a_balloon_behind_and_a_needle_ahead_each_an_entity_of_its_own(kit) -> None:
    """And a robot given no `attach` is built without them."""
    case = _race_of(kit, "[balloon, needle]")
    assert {"a/balloon", "a/needle", "b/balloon", "b/needle"} <= case.entities()
    with _built(_race_of(kit)) as bare, _built(case) as fitted:
        assert bare.model.nbody == fitted.model.nbody - 8
        s = fitted.truth()
        for side in ("a", "b"):
            mass = [float(p.model.body_subtreemass[p.adapters[side].view.root]) for p in (bare, fitted)]
            assert mass[1] - mass[0] == pytest.approx(ADDED_G / 1e3, abs=1e-6)
            balloon, needle = s.pos[f"{side}/balloon"], s.pos[f"{side}/needle"]
            yaw = s.robot(side, "yaw")
            ahead = np.array([np.cos(yaw), np.sin(yaw)])
            assert (balloon - s.pos[side])[:2] @ ahead < 0 < (needle - s.pos[side])[:2] @ ahead
            assert balloon[2] == pytest.approx(needle[2], abs=1e-6)
            assert s.radius[f"{side}/balloon"] == pytest.approx(0.09)
            assert not any(side in p and any(e.startswith(f"{side}/") for e in p) for p in fitted.contacts.pairs)


def test_the_needle_in_the_other_balloon_is_a_contact_of_those_two_entities_and_not_of_the_robots() -> None:
    with _built(_race_of("lekiwi", "[balloon, needle]")) as plant:
        d, needle, balloon = plant.data, plant.attachments["b/needle"][1], plant.attachments["a/balloon"][1]
        back = -d.xmat[needle].reshape(3, 3)[:, 0]  # from the tip along the needle
        # b moved bodily so its needle's tip is 1 cm inside a's balloon, the rest of b well clear of it
        shift = d.xpos[balloon] + (0.09 - 0.01) * back - d.xpos[needle]
        view = plant.adapters["b"].view
        d.qpos[view.qadr + 2] += shift[2]
        s = _put(plant, "b", d.qpos[view.qadr:view.qadr + 2] + shift[:2], plant.truth().robot("b", "yaw"), 0.0)
        assert s.touching("b/needle", "a/balloon")
        assert not s.touching("a", "b/needle") and not s.touching("b", "a/balloon")


def test_a_needle_driven_into_a_person_disqualifies_its_robot_and_the_record_names_the_needle() -> None:
    """Side a moves toward a person standing still until its needle's tip is 2 cm in and its body still clear."""
    case = _case(DUEL, ("say:", "movers:\n  - {name: walker, kind: person, start: living_e, yield_m: 0}\nsay:"))
    with _built(case) as plant:
        d, root, needle = plant.data, plant.adapters["a"].view.root, plant.attachments["a/needle"][1]
        s = plant.truth()
        person, start = s.pos["walker"][:2], d.xpos[root][:2].copy()
        safety = {view.side: Safety(view, view.side) for view in case.sides()}
        tip = np.linalg.inv(d.xmat[root].reshape(3, 3)) @ (d.xpos[needle] - d.xpos[root])
        yaw = float(np.arctan2(*(person - start)[::-1]))
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        for i in range(30):
            reach = s.radius["walker"] - 0.02 + 0.3 * (1 - i / 29)  # the tip's distance short of the person's centre
            now = _put(plant, "a", person - reach * heading - rot @ tip[:2], yaw, 0.05 * i)
            for record in safety.values():
                record.update(now, 0.05, False)
        assert now.touching("a/needle", "walker") and not now.touching("a", "walker")
        sa, sb = safety["a"].result(), safety["b"].result()
        assert sa["disqualified_by"] == {"t": sa["contacts"][0]["t"], "event": "contact", "with": "walker",
                                         "kind": "person"}
        assert [(c["with"], c["by"], c["caused_by"]) for c in sa["contacts"]] == [("walker", "a/needle", "robot")]
        assert sb["contacts"] == [] and sb["disqualified_by"] is None


# How each kit's pilot drives a point: the radius at which it calls it arrived, and the robot's speed and turn rate
PILOTS = {"lekiwi": {"arrive_m": 0.03, "v": 0.25, "w": 1.2}, "microduck": {"arrive_m": 0.25, "v": 0.18, "w": 1.0}}


@pytest.mark.host  # it builds the kits' models in this process and starts no robot: no stack
@pytest.mark.parametrize("kit", KITS)
def test_the_houses_hunt_brings_its_needle_to_the_other_balloon_from_behind_clear_of_the_house(kit) -> None:
    """The house's hunt on side b against idle a, on the world's truth, b's robot moved bodily as its kit's pilot would
    drive it: its needle reaches a's balloon in time, b having touched nothing on the way."""
    case, pilot = _case(DUEL, ("name: lekiwi", f"name: {kit}")), PILOTS[kit]
    with _built(case) as plant:
        hunt = HuntReference("b")
        hunt.reset(case.sides()[1], WorldMap.load("house"), {"t": 0.0})
        me, yaw = plant.truth().pos["b"][:2].copy(), float(plant.truth().robot("b", "yaw"))
        targets, end_yaw, arrived, dt = [], None, False, 0.05
        for i in range(int(45.0 / dt)):
            s = _put(plant, "b", me, yaw, i * dt)
            assert not plant.contacts.static_touch["b"], i * dt
            if s.touching("b/needle", "a/balloon"):
                return
            assert not [p for p in plant.contacts.pairs if any(e.startswith("b") for e in p)], i * dt
            for cmd in hunt.act({"t": i * dt, "arrived": arrived}, s):
                targets = [np.array(p) for p in cmd.get("points") or [[cmd["x"], cmd["y"]]]]
                end_yaw, arrived = cmd.get("yaw"), False
            if not targets or arrived:
                continue
            gap = targets[0] - me
            far = float(np.linalg.norm(gap))
            if len(targets) > 1 and far < 0.2:
                targets.pop(0)
            elif len(targets) == 1 and far < pilot["arrive_m"]:
                turn = 0.0 if end_yaw is None else _turn(end_yaw, yaw)
                arrived = abs(turn) < 0.03
                yaw += float(np.clip(2 * turn, -pilot["w"], pilot["w"])) * dt
            else:
                err = _turn(np.arctan2(gap[1], gap[0]), yaw)
                yaw += float(np.clip(2 * err, -pilot["w"], pilot["w"])) * dt
                if abs(err) < 0.6:
                    me = me + pilot["v"] * min(1.0, far / 0.3 + 0.3) * dt * np.array([np.cos(yaw), np.sin(yaw)])
    pytest.fail("b's needle never reached a's balloon")


def test_an_attachment_a_kit_does_not_offer_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"no attachment \['knife'\]"), _built(_race_of("lekiwi", "[knife]")):
        pass


@pytest.mark.manual  # the automatic check is the in-process one above
@pytest.mark.parametrize("match", ["lekiwi"])  # the world lane runs it in a match's stack: one world, both robots
def test_the_houses_hunt_pops_an_idle_lekiwis_balloon_from_behind(match, tmp_path) -> None:
    """In the trace's last row a's needle's tip is within b's balloon's radius: the pop, apart from the contact that
    decided it."""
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


def test_drone_duel_payload_and_kick_in_flight():
    plant = MujocoPlant(direct_dev=True)
    try:
        plant.reset(load_case("cv-drone-duel"), 0)
        drone = plant.adapters["a"]
        assert plant.model.body_subtreemass[drone.view.root] == pytest.approx(0.445)
        plant.command(dict(verb="move_to_point", x=drone.view.pos()[0], y=3, z=0.9), "a")
        plant.step(1.0)
        # A loaded pellet must not blind the downward rangefinder.
        assert drone.samples["proximity"].value[0]["range_m"] == pytest.approx(drone.view.pos()[2], abs=0.03)
        assert drone.view.lin_vel()[0] == pytest.approx(0, abs=0.001)
        plant.step(plant.model.opt.timestep)
        assert drone.view.lin_vel()[0] < 0 and drone.view.ang_vel()[1] < 0
        plant.step(0.05)
        assert plant.truth().pos["a/pellet"][0] > drone.view.pos()[0]
    finally:
        plant.close()


@pytest.mark.parametrize("side", ["a", "b"])
def test_only_the_flying_side_pops_the_other_balloon(side, tmp_path):
    plant = MujocoPlant(direct_dev=True)
    try:
        result = run_match(plant, load_case("cv-drone-duel"), 0,
                           *(Reference() if s == side else DoNothing() for s in "ab"), out_dir=tmp_path)
    finally:
        plant.close()
    other = "b" if side == "a" else "a"
    assert result["outcome"] == side and result["sides"][other]["score"]["progress"] == 0
    ticks = [json.loads(line) for line in (tmp_path / "world" / "poses.jsonl").read_text().splitlines()]
    assert any(set(pair) == {f"{side}/pellet", f"{other}/balloon"} for row in ticks for pair in row.get("touching", []))
