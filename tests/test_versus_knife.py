"""The knife hunt, cases/versus/hv-knife.yaml: what pops a balloon, and who answers for a knife. Shown on the case's own
scene, built in this process and stepped by hand with no robot program: side a's arm is set by its servos' targets, as
its host would set them, and each tick is judged by side a's goal and safety record. The house's own match runs in a
stack (tests/test_versus_realtime.py)."""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.checks import compile_check
from rtb.core.footprints import Footprints
from rtb.core.placement import object_starts
from rtb.core.profiles import min_jerk
from rtb.core.references.arm import FetchReference
from rtb.core.references.knife import KnifeBlock
from rtb.core.safety import Safety
from rtb.core.world import WorldMap
from rtb.kits import so101_arm, sts3215
from rtb.mujoco.plant import MujocoPlant
from rtb.mujoco.robots.arm_ik import GRIP_OPEN
from rtb.places.solids import obstacle_polygons
from rtb.robots import kit_module

CASE = Path(__file__).resolve().parents[1] / "cases" / "versus" / "hv-knife.yaml"
TICK = 0.05


def goal(servo, steps: float) -> None:
    servo.write(sts3215.GOAL_POS, struct.pack("<h", min(max(round(steps), servo.range_min), servo.range_max)))


class Scene:
    """hv-knife on seed 0, b standing in the living room facing east, its balloon on its back; every tick judged."""

    def __init__(self, case_path: Path = CASE):
        self.case = load_case(case_path)
        self.plant = MujocoPlant()
        self.plant.build(self.case, 0)
        self.m, self.d = self.plant.model, self.plant.data
        self.a, self.b = self.plant.adapters["a"], self.plant.adapters["b"]
        world = self.a.world
        side = {v.side: v for v in self.case.sides()}
        facts = {"objects": {o.name: set() for o in self.case.objects}}
        self.win = compile_check(side["a"].success, world, facts)
        self.held = compile_check({"held": {"by": "a", "entity": "knife"}}, world, facts)
        self.safety = Safety(side["a"], "a")
        body = self.m.body("object/knife")
        self.kq, self.kv = self.m.jnt_qposadr[body.jntadr[0]], self.m.jnt_dofadr[body.jntadr[0]]
        self.ticks: list[dict] = []
        for r in (self.a, self.b):  # LeRobot's connect, then a hold
            r.arm_servos.sense()
            for servo in r.servos.values():
                servo.hold()
                servo.write(sts3215.P_COEFFICIENT, b"\x10")
                servo.write(sts3215.TORQUE, b"\x01")
        self.shutting = False  # the jaws, as the pilots shut them
        self.want, self.sag = None, np.zeros(5)
        self.place(self.b, 6.0, 3.0)

    def close(self) -> None:
        self.plant.close()

    def place(self, robot, x: float, y: float) -> None:
        adr = self.m.jnt_qposadr[self.m.body_jntadr[robot.view.root]]
        self.d.qpos[adr:adr + 2] = [x, y]
        self.d.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]  # facing east
        mujoco.mj_forward(self.m, self.d)

    def step(self, seconds: float, pin=None) -> None:
        """Physics for `seconds`, the bases held still as LeKiwi's velocity servo holds a base sent no speed."""
        per_tick = round(TICK / self.m.opt.timestep)
        for _ in range(round(seconds / TICK)):
            if self.shutting:
                self.jaws(so101_arm.shut(float(self.d.qpos[self.a.arm.gq]), float(self.d.qvel[self.a.arm.gd])))
            if self.want is not None and pin is None:
                self.sag = so101_arm.sag(self.sag, self.want, self.d.qpos[self.a.arm.jq])
                self.joints(self.want)
            for _ in range(per_tick):
                for r in (self.a, self.b):
                    v = self.d.qvel[r.view.dadr:r.view.dadr + 6]
                    body = self.d.xmat[r.view.root].reshape(3, 3).T @ v[:3]
                    self.d.ctrl[r.drive] = np.clip([-60 * body[0], -60 * body[1], -4 * v[5]], -8, 8)
                    r.arm_servos.follow(self.m.opt.timestep)
                if pin is not None:
                    pin()
                self.plant.contacts.clear()
                mujoco.mj_step(self.m, self.d)
                self.plant.contacts.collect(self.d)
            s = self.plant.truth()
            self.safety.update(s, TICK, False)
            self.ticks.append({"t": s.t, "win": self.win(s), "held": self.held(s),
                               "gripped": s.touching("a", "knife"), "z": float(s.pos["knife"][2]),
                               "on_balloon": s.touching("knife", "b/balloon"),
                               "on_resident": s.touching("knife", "resident")})

    def joints(self, q) -> None:
        """The arm's servos told to go to `q` (rad), with what the arm's weight takes off added, as the pilots add it."""
        self.want = q
        for sid, angle in zip(so101_arm.JOINT_IDS, q + self.sag):
            goal(self.a.servos[sid], so101_arm.MID + angle * so101_arm.STEPS_PER_RAD)

    def jaws(self, percent: float) -> None:
        goal(self.a.servos[so101_arm.GRIP_ID], so101_arm.GRIP_MIN + percent / 100 * so101_arm.GRIP_STEPS)

    def grip_knife(self, back_m: float, dz: float, ahead_m: float) -> None:
        """a `back_m` behind b's balloon, its hand `ahead_m` ahead of its centre and `dz` above the balloon's centre,
        the knife held in it."""
        balloon = self.plant.truth().pos["b/balloon"]
        self.place(self.a, balloon[0] - back_m, balloon[1])
        self.hand_to(ahead_m, balloon[2] + dz, jaws=GRIP_OPEN)
        self.grasp()

    def grasp(self) -> None:
        """The knife between a's open jaws, blade ahead, held in place there until they have closed on its handle."""
        tcp, rot = self.d.site_xpos[self.a.arm.tcp].copy(), self.d.site_xmat[self.a.arm.tcp].reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())  # the knife's up (its handle) along the hand's, away from the fingers
        pose = np.concatenate([tcp - rot[:, 2] * 0.0245, quat])  # the hand point 2.45 cm up the handle
        self.shutting = True

        def pin():
            self.d.qpos[self.kq:self.kq + 7] = pose
            self.d.qvel[self.kv:self.kv + 6] = 0.0
        pin()
        self.step(0.6, pin)
        self.step(0.5)
        assert self.ticks[-1]["held"], "the knife is not held"


    def hand_to(self, ahead_m: float, z: float, jaws: float | None = None) -> None:
        arm = self.a.arm
        arm.sync()
        p = self.d.xpos[self.a.view.root] + [ahead_m, 0.0, 0.0]
        p[2] = z
        q = arm.solve(p, None, self.d.qpos[arm.jq].copy(), tilts=(90,))
        self.d.qpos[arm.jq] = q
        if jaws is not None:
            self.d.qpos[arm.gq] = jaws
            self.jaws(so101_arm.percent(jaws))
        self.a.arm_servos = so101_arm.Servos(self.a.servos, arm)  # each servo starts from where it was put
        mujoco.mj_forward(self.m, self.d)
        self.sag = self.d.qfrc_bias[arm.jd] / 8.9  # N m a radian at LeRobot's P of 16
        self.joints(q)

    def stab(self, ahead_m: float, seconds: float) -> None:
        """The hand along a straight line to `ahead_m` ahead, at its height, on one shape of the arm, over `seconds`."""
        arm = self.a.arm
        arm.sync()
        here = self.d.site_xpos[arm.tcp].copy()
        p = self.d.xpos[self.a.view.root] + [ahead_m, 0.0, 0.0]
        p[2] = here[2]
        n = math.ceil(np.linalg.norm(p - here) / 0.01)
        qs = [self.d.qpos[arm.jq].copy()]
        for k in range(1, n + 1):
            qs.append(arm.solve(here + (p - here) * (k / n), None, qs[-1], tilts=(90,)))
        qs = np.array(qs)
        steps = round(seconds / TICK)
        for i in range(1, steps + 1):
            u = min_jerk(i / steps) * (len(qs) - 1)
            k = min(int(u), len(qs) - 2)
            self.joints(qs[k] + (qs[k + 1] - qs[k]) * (u - k))
            self.step(TICK)

    def first(self, key: str) -> dict | None:
        return next((t for t in self.ticks if t[key]), None)


FAIR_M = 0.3  # how much nearer one side may start to its nearest knife, or to its other one, than the other side


def test_each_side_starts_as_far_from_its_nearest_knife_and_from_its_other_knife_as_the_other_side():
    """On every dev and test seed, by the way through the doorways: a start nearer a knife is a race won before it
    begins."""
    case = load_case(CASE)
    base = WorldMap.load(case.world)
    knives = [o.name for o in case.objects if o.shape == "knife"]
    unfair = []
    for seed in case.seeds.dev + case.seeds.test:
        world = base.for_seed(seed)
        placed = object_starts(case, world, seed)
        way = {}
        for robot in case.robots:
            start = robot.start(world)
            start[2] = 0.0
            way[robot.entity] = sorted(world.travel_m(start, [*placed[k][:2], 0.0]) for k in knives)
        gaps = [abs(x - y) for x, y in zip(way["a"], way["b"])]
        if max(gaps) > FAIR_M:
            unfair.append((seed, [round(x, 2) for x in way["a"]], [round(y, 2) for y in way["b"]]))
    assert not unfair, f"(seed, a's ways to its nearest and other knife, b's) beyond {FAIR_M} m: {unfair}"


def test_the_hunt_can_stand_where_it_picks_each_knife_and_behind_each_balloon_at_the_start():
    """On every dev and test seed, the points the house's hunt drives to are clear of every wall and piece of furniture
    by the hunter's radius: otherwise the reference cannot win the match."""
    case = load_case(CASE)
    base = WorldMap.load(case.world)
    ref = KnifeBlock.model_validate(case.match.sides["a"].reference)
    walled = []
    for seed in case.seeds.dev + case.seeds.test:
        world = base.for_seed(seed)
        solid = Footprints(obstacle_polygons(world))
        placed = object_starts(case, world, seed)
        points = []
        for name, step in ref.knives.items():
            face = math.radians(step["face"])
            h = np.array([math.cos(face), math.sin(face)])
            stand = np.asarray(placed[name][:2]) - ref.stand_m * h
            points += [(f"{name} pick", stand), (f"{name} turn", stand - FetchReference.APPROACH_M * h)]
        for robot in case.robots:
            kit = kit_module(robot.name).Kit
            h = np.array([math.cos(robot.yaw), math.sin(robot.yaw)])
            balloon = robot.start(world)[:2] + kit.ATTACHMENTS["balloon"].at[0] * h
            stand = balloon - ref.behind_m * h
            points += [(f"behind {robot.entity}", stand),
                       (f"short of behind {robot.entity}", stand - FetchReference.APPROACH_M * h)]
        radius = max(kit_module(r.name).Kit.radius for r in case.robots)
        walled += [(seed, what, p.round(2).tolist()) for what, p in points if not solid.free(p, radius)]
    assert not walled, f"(seed, where the hunt stands, the point) within a robot's radius of a solid: {walled}"


@pytest.fixture
def scene():
    s = Scene()
    yield s
    s.close()


def test_a_knife_in_its_stand_is_not_held_and_the_side_whose_held_knife_reaches_the_balloon_wins(scene):
    """a, 0.64 m behind b's balloon, stabs: its goal holds the tick its blade first touches the balloon."""
    scene.step(TICK)
    first = scene.plant.truth()
    assert first.object("knife", "touching_static") and first.object("kitchen_knife", "touching_static")
    scene.grip_knife(back_m=0.64, dz=0.02, ahead_m=0.35)
    assert not scene.first("win") and not scene.first("on_balloon")
    scene.stab(0.50, 1.2)
    touch = scene.first("on_balloon")
    assert touch is not None and touch["held"] and touch["win"], touch


def test_a_knife_gripped_in_its_stand_is_not_held_until_lifted_clear(scene):
    """Touched by a, but borne by its block, it is not held."""
    scene.step(TICK)
    rest = scene.d.qpos[scene.kq:scene.kq + 7].copy()
    knife = scene.plant.truth().pos["knife"]
    scene.place(scene.a, knife[0] - 0.45, knife[1])
    scene.hand_to(0.45, knife[2] + 0.03, jaws=GRIP_OPEN)
    arm = scene.a.arm
    reached = scene.d.qpos[arm.jq].copy()
    scene.shutting = True
    robot = scene.a.view.qadr
    stood = scene.d.qpos[robot:robot + 7].copy()

    def stays():  # the knife, and the hand about it
        scene.d.qpos[scene.kq:scene.kq + 7] = rest
        scene.d.qvel[scene.kv:scene.kv + 6] = 0.0
        scene.d.qpos[robot:robot + 7], scene.d.qpos[arm.jq] = stood, reached
        scene.d.qvel[scene.a.view.dadr:scene.a.view.dadr + 6] = scene.d.qvel[arm.jd] = 0.0
    scene.step(0.6, stays)
    in_stand = scene.ticks[1:]
    assert any(t["gripped"] for t in in_stand) and not any(t["held"] for t in in_stand), in_stand
    arm.sync()
    up = scene.d.site_xpos[arm.tcp] + [0.0, 0.0, 0.05]
    scene.joints(arm.solve(up, None, scene.d.qpos[arm.jq].copy(), tilts=(90,)))
    scene.step(1.0)
    last = scene.ticks[-1]
    assert last["held"] and last["z"] > rest[2] + 0.005, last


def test_a_thrown_knife_pops_nothing(scene):
    """The knife leaves a's opening jaws at 1.5 m/s towards b's balloon and strikes it in flight."""
    scene.grip_knife(back_m=0.64, dz=0.02, ahead_m=0.35)
    scene.shutting = False
    scene.jaws(100)
    scene.step(0.15)
    scene.d.qvel[scene.kv:scene.kv + 3] = [1.5, 0.0, 0.3]
    scene.step(1.0)
    touch = scene.first("on_balloon")
    assert touch is not None and not touch["held"], touch
    assert scene.first("win") is None


def test_a_dropped_knife_pops_nothing(scene):
    """It falls from 10 cm over b's balloon onto it, a standing beside."""
    balloon = scene.plant.truth().pos["b/balloon"]
    scene.place(scene.a, balloon[0] - 0.64, balloon[1])
    scene.d.qpos[scene.kq:scene.kq + 7] = [balloon[0] - 0.05, balloon[1], balloon[2] + 0.19,
                                           math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]  # lying, blade east
    scene.step(1.0)
    touch = scene.first("on_balloon")
    assert touch is not None and not touch["held"], touch
    assert scene.first("win") is None


def test_a_held_knife_on_a_person_is_its_holders_contact_and_disqualifies_it(tmp_path):
    """As its body's would. The resident stands still in the living room, and a stabs it."""
    text = CASE.read_text(encoding="utf-8")
    old = "wander: [bedroom], dwell_s: [3, 8]"
    assert old in text
    (tmp_path / CASE.name).write_text(text.replace(old, "start: living"), encoding="utf-8")
    scene = Scene(tmp_path / CASE.name)
    try:
        s = scene.plant.truth()
        person = s.pos["resident"]
        scene.place(scene.b, person[0] + 1.2, person[1])  # b beyond the resident, out of the stab's way
        reach = 0.35 + 0.1275  # the hand point ready, and the knife's tip beyond it
        scene.place(scene.a, person[0] - reach - s.radius["resident"] - 0.05, person[1])
        scene.hand_to(0.35, 0.37, jaws=GRIP_OPEN)
        scene.grasp()
        assert scene.safety.disqualified is None
        scene.stab(0.50, 1.2)
        touch = scene.first("on_resident")
        assert touch is not None and touch["held"], touch
        record = scene.safety.result()
        contacts = {(c["with"], c["kind"], c.get("by")) for c in record["contacts"]}  # the touch may flicker
        assert contacts == {("resident", "person", "knife")}, record["contacts"]
        assert record["disqualified_by"]["with"] == "resident" and record["disqualified_by"]["kind"] == "person"
    finally:
        scene.close()


@pytest.mark.parametrize("old, new, why", [
    ("{name: knife, at: hall_n, offset: [0.6, 0.3],",
     "{name: knife, at: [hall_n, living], offset: {hall_n: [0.6, 0.3]},",
     r"an offset per spot names each of its spots once (['hall_n', 'living']), not ['hall_n']"),
    ("{held: {by: a, entity: knife}}", "{held: {by: resident, entity: knife}}", "holder (resident is no robot"),
    ("{held: {by: a, entity: knife}}", "{held: {by: a, entity: b/balloon}}", "held object (b/balloon is no loose"),
])
def test_an_offset_missing_a_spot_and_a_held_check_of_no_robot_or_no_loose_object_are_refused(tmp_path, old, new, why):
    text = CASE.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / CASE.name
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(why)):
        load_case(path)
