"""`rtb scene audit`: what stands in the way of a case, from its text (`audit_case`) and its own scene. `rtb prove`
shows whether a case can be done; this says why it can't."""

from __future__ import annotations

import math
import re
from contextlib import closing
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..core.case import Case
from ..core.case_arg import resolve_case
from ..core.checks import LEAVES, nodes, wanted
from ..core.footprints import Footprints
from ..places.solids import obstacle_polygons
from ..core.world import WorldMap
from ..kits.wire import kit_link
from ..mujoco.plant import MujocoPlant
from ..mujoco.scene_probe import evaluate_checks_at_current_state, teleport_robot
from .reach import reach

STUCK_M = 0.012  # deeper than things rest in one another
MOVED_M, CREEP_MPS = 0.08, 0.008  # what a thing may move as it comes to rest, and how fast it may still slide after
ARM_M = 0.6  # how near its edge a robot comes to what it works on
VIEWS = 48  # places looked from


def _told(case: Case, task: Any) -> str:
    """The words a task's solvers are given, each robot's own directions included."""
    return " ".join((task.say, task.brief.text, task.brief.directions, *(e.directions for e in case.roster or [])))


def _unsaid_distances(case: Case) -> list[str]:
    """The distances a task's check asks for (`near`, `follows`) that nothing its solver is told gives it."""
    unsaid = []
    for task in case.tasks or [case]:
        told = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", _told(case, task))}
        asked = [(op, arg.get("d") if op == "near" else (arg.get("band") or [None])[-1])
                 for op, arg, _ in nodes(task.success) if op in ("near", "follows")]
        unsaid += [f"{kind} {metres:g} m" for kind, metres in dict.fromkeys(asked)
                   if metres is not None and not {float(metres), round(metres * 100, 6)} & told]
    return unsaid


def _places_asked(tree: Any) -> list[list[str]]:
    """The regions a check wants something in, those of an `any` together: one is enough. Not what it forbids."""
    if isinstance(tree, list):
        return [group for part in tree for group in _places_asked(part)]
    if not isinstance(tree, dict):
        return []
    (op, arg), *_ = tree.items()
    if op == "any" or op in LEAVES:
        names = [leaf["region"] for _, leaf in wanted(tree) if "region" in leaf]
        return [names] if names else []
    return [] if op in ("not", "never") else _places_asked(list(arg.values()) if isinstance(arg, dict) else arg)


def _unsaid_regions(case: Case) -> list[str]:
    """The regions a task's check asks for that share no word of their name with what its solver is told."""
    unsaid: dict[str, None] = {}
    for task in case.tasks or [case]:
        told = _told(case, task).lower()
        for names in _places_asked(task.success):
            if not any(w in told for name in names for w in re.findall(r"[a-z]{3,}", name.lower())):
                unsaid[" or ".join(sorted(set(names)))] = None
    return list(unsaid)


def audit_case(case: Case) -> list[dict[str, str]]:
    """What in its text makes it unfair, or easy to win without doing the task. An `error` keeps it from a proof."""
    found: list[dict[str, str]] = []

    def find(code: str, detail: str, severity: str = "warn") -> None:
        found.append({"severity": severity, "code": code, "detail": detail})

    if len(case.say.strip()) < 8:
        find("weak_prompt", "`say` is empty or under 8 characters", "error")
    for unsaid in _unsaid_distances(case):
        find("unsaid_distance", f"the check asks {unsaid}, and nothing the solver is told says so")
    for unsaid in _unsaid_regions(case):
        find("unsaid_region", f"the check asks for {unsaid}, and nothing the solver is told names it")
    for task in case.tasks or [case]:
        for m in task.milestones:
            if "inside" in m.check.get("not", {}):
                find("pays_for_leaving",
                     f"milestone {m.name!r} pays for leaving a place, whichever way the robot goes")
    if len(case.seeds.dev) < 2:
        find("single_seed", "only one dev seed: with two or more, a solver can't pass by coordinates it has learnt")
    if case.limit_s > 600.0:
        find("excessive_limit", f"limit_s is {case.limit_s:g} s, over 600 s: a tight one leaves no time to try "
                                "everything")
    ops = {op for op, *_ in nodes(case.success)}
    if "inside" in ops and not ops & {"held_for", "at_rest"} and any(o.name in str(case.success) for o in case.objects):
        find("unheld_delivery", "an object only has to be `inside`, with no `held_for` or `at_rest`: thrown through the "
                                "region, it passes")
    return found


def audit_scene(source: str | Path | Case, *, seed: int = 0, robot: str | None = None) -> dict[str, Any]:
    case = resolve_case(source, robot=robot)
    world = WorldMap.load(case.world).for_seed(seed)
    said = audit_case(case)
    errors = [f["detail"] for f in said if f["severity"] == "error"]
    warnings = [f["detail"] for f in said if f["severity"] == "warn"]
    errors += [f"{r.name} has no wire a sealed solver can reach it over" for r in case.robots if kit_link(r.name) is None]
    ways: dict[str, dict[str, float | None]] = {}
    if case.engine == "mujoco":
        with closing(MujocoPlant(direct_dev=True)) as plant:
            plant.build(case, seed)
            errors += _joints(plant, case)
            for entity in plant.adapters:
                more, ways[entity] = _robot(plant, case, world, entity, seed)
                errors += more
            warnings += [f"{entity}'s camera {name} sees one flat colour: what is it inside of?"
                         for entity, eye in plant.eyes.items() for name, rgb in eye.look().items() if rgb.std() < 2.0]
            warnings += _stuck(plant) + settling(plant, case)
    return {"ok": not errors, "case": case.id, "world": case.world, "robots": {r.entity: r.name for r in case.robots}, "seed": seed,
            "errors": errors, "warnings": warnings, "ways_m": ways}


def render(found: dict[str, Any]) -> str:
    return "\n".join([f"{found['case']}: {'nothing in the way' if found['ok'] else 'it can not be done as it is'}",
                      *(f"  error: {line}" for line in found["errors"]),
                      *(f"  warning: {line}" for line in found["warnings"]),
                      *(f"  {robot} goes {metres} m to {name}" for robot, ways in found["ways_m"].items()
                        for name, metres in ways.items())])


def _stuck(plant) -> list[str]:
    """What is in something else at the start."""
    m, stuck = plant.model, {}
    whose = {int(b): name for name, b in plant.object_bodies.items()}
    whose |= {int(b): entity for entity, a in plant.adapters.items() for b in a.view.bodies}
    for contact in plant.data.contact:
        geoms = [m.geom(g) for g in (contact.geom1, contact.geom2)]
        names = [whose.get(int(g.bodyid[0])) for g in geoms]
        if contact.dist < -STUCK_M and names[0] != names[1]:
            stuck[" and ".join(n or g.name for n, g in zip(names, geoms))] = -contact.dist
    return [f"{both} are {deep * 1000:.0f} mm into one another at the start" for both, deep in stuck.items()]


def settling(plant, case: Case) -> list[str]:
    """What does not come to rest in the world's first second, while nobody drives the robots. A thrown object is not
    meant to."""
    m, d = plant.model, plant.data
    thrown = {o.name for o in case.objects if o.velocity is not None}
    things = {name: body for name, body in plant.object_bodies.items() if name not in thrown}

    def after(seconds: float) -> dict[str, np.ndarray]:
        for _ in range(round(seconds / m.opt.timestep)):
            mujoco.mj_step(m, d)
        return {name: d.xpos[body].copy() for name, body in things.items()}

    start, half, end = after(0.0), after(0.5), after(0.5)
    if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
        return ["the physics breaks down in the first second"]
    found = [f"{entity} falls out of the world" for entity, robot in plant.adapters.items()
             if robot.view.pos()[2] < -0.5]
    for name, at in end.items():
        moved = float(np.linalg.norm(at - start[name]))
        sliding = float(np.linalg.norm((at - half[name])[:2])) / 0.5
        if moved > MOVED_M:
            how = "falls" if start[name][2] - at[2] > moved / 2 else "moves"
            found.append(f"{name} {how} {moved:.2f} m in the first second")
        elif sliding > CREEP_MPS:
            found.append(f"{name} still slides at {sliding * 1000:.0f} mm/s after the first second")
    return found


def _goals(case: Case, entity: str | None = None) -> list[Any]:
    if case.match:
        return [side.success for side in case.sides() if entity in (None, side.robot.entity)]
    return [task.success for task in case.tasks or [case]]


def _joints(plant, case: Case) -> list[str]:
    """Goals for a joint that its own stops keep it from."""
    m, wrong = plant.model, []
    for op, leaf in wanted(_goals(case)):
        joint = plant.articulated.joints.get(leaf.get("entity"), {}).get(leaf.get("joint")) if op == "joint_state" else None
        if joint is None:
            continue
        j = int(np.flatnonzero(m.jnt_qposadr == joint)[0])
        (lo, hi), tol = m.jnt_range[j], leaf.get("tol", 0.05)
        least = leaf["target"] - tol if "target" in leaf else leaf.get("min", -math.inf)
        most = leaf["target"] + tol if "target" in leaf else leaf.get("max", math.inf)
        if m.jnt_limited[j] and (least > hi or most < lo):
            wrong.append(f"{leaf['entity']}'s {leaf['joint']} turns from {lo:.2f} to {hi:.2f}, never to what the goal asks")
    return wrong


def _robot(plant, case: Case, world: WorldMap, entity: str, seed: int) -> tuple[list[str], dict[str, float | None]]:
    """What keeps this robot from what its goals name, and how far each of those is by the way it would go."""
    robot, truth, goals = plant.adapters[entity], plant.truth(), _goals(case, entity)
    others = set(plant.adapters) - {entity}
    asked = [(op, leaf) for op, leaf in wanted(goals) if entity in leaf.values() or not others & {v for v in leaf.values() if isinstance(v, str)}]
    own = {leaf["region"] for op, leaf in asked if leaf.get("region") in world.regions and leaf.get("entity", entity) == entity}
    things = {name for _, leaf in asked for name in leaf.values() if isinstance(name, str) and name != entity and name in truth.pos}
    put = {leaf["region"] for _, leaf in asked if leaf.get("region") in world.regions} - own
    at = {name: (np.asarray(truth.pos[name], float),) * 2 for name in things} | {
        name: (np.array(world.regions[name].min, float), np.array(world.regions[name].max, float)) for name in put}  # corner to corner
    if robot.fixed:
        spec = next(r for r in case.robots if r.entity == entity)
        points = {name: [*(lo + hi)[:2] / 2, lo[2] + 0.02] for name, (lo, hi) in at.items()
                  if (name in plant.object_bodies or name in put) and len(lo) > 2}
        got = reach(spec.name, robot.view.pos(), math.degrees(spec.yaw), points)["points"] if points else {}
        return [f"{entity} can't reach {name}, fingers down" for name, to in got.items() if not to["reachable"]], {}
    flies = robot.motors_stopped() is not None
    ground = _Ground(world, robot, truth, flies)
    ways = ({name: ground.way(ground.inside(world.regions[name])) for name in sorted(own)}
            | {name: ground.way(ground.near(lo, hi, robot.radius + ARM_M)) for name, (lo, hi) in at.items()})
    wrong = [f"{entity}, {2 * robot.radius:.2f} m wide, finds no way to {name}" for name, m in ways.items() if m is None]
    for spec, rooms in _sights(goals):
        if spec["entity"] in truth.pos and spec.get("by", entity) == entity and not _seen(
                plant, case, world, entity, seed, spec, ground.reached(), rooms, flies):
            wrong.append(f"{entity} can't see {spec['entity']} as the goal asks from any of the {VIEWS} places tried "
                         "(try one: rtb see CASE --view camera --pose X,Y,YAW --eval-checks)")
    return wrong, ways


def _sights(tree: Any, rooms: tuple[str, ...] = ()) -> list[tuple[dict, tuple[str, ...]]]:
    """Each `in_view` a tree wants, with the regions the robot must be in at the same moment."""
    if isinstance(tree, list):
        return [sight for part in tree for sight in _sights(part, rooms)]
    if not isinstance(tree, dict):
        return []
    if "in_view" in tree:
        return [(tree["in_view"], rooms)]
    rooms += tuple(part["inside"]["region"] for part in tree.get("all", ()) if "inside" in part)
    return [sight for op, arg in tree.items() if op not in ("not", "never") for sight in _sights(arg, rooms)]


def _seen(plant, case: Case, world: WorldMap, entity: str, seed: int, spec: dict, places: np.ndarray, rooms, flies: bool) -> bool:
    """Whether the referee itself says yes at one of the places the robot gets to, turned toward the thing."""
    at = plant.truth().pos[spec["entity"]]
    for room in rooms:
        lo, hi = np.array(world.regions[room].min[:2]), np.array(world.regions[room].max[:2])
        places = places[((places >= lo) & (places <= hi)).all(1)]
    far = np.linalg.norm(places - at[:2], axis=1)
    places = places[(far >= max(spec.get("min_m", 0.0), 0.35)) & (far <= spec.get("max_m", math.inf))]
    places = np.random.default_rng(0).permutation(places)[:VIEWS]
    probe = case.model_copy(update={"success": {"in_view": spec}, "milestones": [], "tasks": None, "match": None,
                                    "robots": [r for r in case.robots if r.entity == entity]})
    was = plant.data.qpos.copy(), plant.data.qvel.copy()
    try:
        for x, y in places:
            for z in (at[2] + 0.3, at[2] + 1.0, at[2] + 2.5) if flies else (None,):
                teleport_robot(plant, x, y, math.degrees(math.atan2(at[1] - y, at[0] - x)), z=z, entity=entity)
                if evaluate_checks_at_current_state(plant, probe, world, seed)["basis_holding"]:
                    return True
        return False
    finally:
        plant.data.qpos[:], plant.data.qvel[:] = was
        mujoco.mj_forward(plant.model, plant.data)
        plant.invalidate_sights()


class _Ground:
    """The ground a robot fits on, in squares, and how far each is from where it stands."""

    def __init__(self, world: WorldMap, robot, truth, flies: bool):
        stands = robot.view.pos()[:2]
        marks = np.array([stands, *(p[:2] for p in truth.pos.values()), *(p[:2] for p in world.spots.values()),
                          *(c[:2] for r in world.regions.values() for c in (r.min, r.max))], float)
        self.lo = marks.min(0) - 1.0
        extent = marks.max(0) + 1.0 - self.lo
        self.cell = max(0.1, float(extent.max()) / 300)
        self.shape = tuple(np.ceil(extent / self.cell).astype(int))
        at = self.lo + (np.indices(self.shape).reshape(2, -1).T + 0.5) * self.cell
        # what is no higher than where a ramp or stairs lead is ground
        place = world.extra["place"]
        up = max((max(way.get("z0", 0.0), way.get("z1", 0.0)) for way in (*place.get("ramps", ()), *place.get("stairs", ()))), default=0.0)
        solid = Footprints([] if flies else obstacle_polygons(world, (up + 0.06, up + 0.06 + 2 * robot.half_height)))
        free = solid.free_each(at, robot.radius).reshape(self.shape)
        start = self.square(stands)
        self.far, edge = {start: 0.0}, [start]
        for i, j in edge:  # breadth first; `edge` grows as it goes
            for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if n not in self.far and 0 <= n[0] < self.shape[0] and 0 <= n[1] < self.shape[1] and free[n]:
                    self.far[n] = self.far[i, j] + self.cell
                    edge.append(n)

    def square(self, p) -> tuple[int, int]:
        return tuple(int(k) for k in (np.asarray(p[:2]) - self.lo) // self.cell)

    def reached(self) -> np.ndarray:
        return self.lo + (np.array([*self.far]) + 0.5) * self.cell

    def inside(self, region) -> np.ndarray:
        at = self.reached()
        return ((at >= np.array(region.min[:2]) - self.cell / 2) & (at <= np.array(region.max[:2]) + self.cell / 2)).all(1)

    def near(self, lo, hi, within: float) -> np.ndarray:
        at = self.reached()
        return np.linalg.norm(np.maximum(0.0, np.maximum(lo[:2] - at, at - hi[:2])), axis=1) <= within

    def way(self, there: np.ndarray) -> float | None:
        """How far the nearest of the squares `there` is; None with no way to any."""
        return round(float(np.array([*self.far.values()])[there].min()), 2) if there.any() else None
