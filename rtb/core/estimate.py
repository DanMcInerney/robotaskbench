"""How long the scripted reference takes over a task, by the map: this sets a time limit where no run is recorded
(`Case.limits`). It is never a result's `reference_time_s`.

It is the way's length over the body's pace, plus what stops and turns cost (`Sheet.pace`), times the pace's `margin`:
long on purpose, since a chain ends at the first task that runs out of time.
- A Go, a Dock and a Find are timed whole, but not where someone may come near the way or a thing put down lies on it.
- For the other blocks only the way there is timed, and added to the flat limit.
- Where the task before may have ended at several places, the longest way counts, and only lengthens the limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..kits.sheet import Pace
from .case import Case
from .checks.tree import claim_hold_s, regions_in
from .world import WorldMap

ESTIMATED = ("go", "dock", "find")
# the blocks timed only for the way there, each with its own kind of reference
THERE = {"push": "push", "carry": "fetch", "pickup": "fetch", "place": "fetch", "cover": "coverage", "follow": "track",
         "inspect": "inspect"}


@dataclass(frozen=True)
class Way:
    """The reference's way over one task. `fixed_s` is a Find's extra: a flyer's descent, and the wait for a mover that
    the reference takes for someone in its way."""

    length_m: float
    legs: int
    dock: bool = False
    find: bool = False
    fixed_s: float = 0.0

    def fitted_s(self, pace: Pace) -> float:
        t = pace.start_s + self.length_m / pace.speed_mps + pace.leg_s * (self.legs - 1)
        if self.dock:
            t += pace.dock_s
        if self.find:
            t += pace.find_s + self.fixed_s
        return t

    def time_s(self, pace: Pace) -> float:
        return pace.margin * self.fitted_s(pace)


# The fake engine's point: its default top speed, and `start_s` measured over three tasks on the flat map.
PACE = Pace(start_s=1.8, speed_mps=0.6)


def pace_for(robot: str) -> Pace | None:
    from ..robots import sheet_for
    from .categories import POINT

    if robot == POINT:
        return PACE
    sheet = sheet_for(robot)
    return None if sheet is None else sheet.pace


@dataclass(frozen=True)
class Estimate:
    """The map's times (s) for one task. `farthest` is `whole` from the farthest place the robot may stand."""

    whole: float | None = None
    there: float | None = None
    farthest: float | None = None


def estimates(case: Case, seed: int) -> list[Estimate]:
    pace = pace_for(case.robot.name) if not case.is_multi_robot else None
    if pace is None:
        return [Estimate() for _ in case.legs()]

    def longest(ways: list[Way]) -> float | None:
        return max((float(way.time_s(pace)) for way in ways), default=None)

    return [Estimate(whole=longest(task.whole) if task.start_known else None, there=longest(task.there),
                     farthest=None if task.start_known else longest(task.whole))
            for task in _walk(case, seed, pace.speed_mps)]


def reference_estimates(case: Case, seed: int) -> list[float | None]:
    return [e.whole for e in estimates(case, seed)]


def reference_ways(case: Case, seed: int, speed_mps: float) -> list[Way | None]:
    return [task.whole[0] if task.start_known and task.whole else None for task in _walk(case, seed, speed_mps)]


@dataclass(frozen=True)
class _Task:
    """One task's ways, from its one known start or from each place the robot may stand."""

    start_known: bool
    whole: list[Way]
    there: list[Way]


def _walk(case: Case, seed: int, speed_mps: float) -> list[_Task]:
    from . import scene
    from .categories import footprint_radius

    world = WorldMap.load(case.world).for_seed(seed)
    stands = [np.asarray(case.robot.start(world)[:2], dtype=float)]  # none: nothing says where it may stand
    known = True  # the one place where it does stand
    radius = footprint_radius(case.robot.name) or 0.0
    left: list[tuple[np.ndarray, float]] = []  # each thing left, and how near the robot's middle touches it
    tasks: list[_Task] = []
    for leg in case.legs():
        task, ends, leaves = _Task(known, [], []), [], None
        for here in stands:
            if leg.category[0] in ESTIMATED:
                found = _way(leg, world, seed, here, speed_mps)
                if found is None:
                    continue
                whole, end, line = found
                # Near someone the reference would wait, and into a thing left there it would drive on.
                if not known or (_people_gap(leg, world, line) >= scene.PERSON_CLEAR_M - 1e-9
                                 and all(_apart(line, at) >= touch for at, touch in left)):
                    task.whole.append(whole)
            else:
                found = _there(leg, world, seed, here)
                if found is None:
                    continue
                there, end, leaves = found
                task.there.append(there)
            if end is not None:
                ends.append(end)
        tasks.append(task)
        if leaves is not None:
            at, half = leaves
            left.append((at, radius + half))
        if not ends:
            known, ends = False, _may_end(leg, world)
        stands = list({tuple(np.round(end, 3)): end for end in ends}.values())
    return tasks


def _is_its_blocks(leg: Case) -> bool:
    return len(leg.category) == 1 and leg.category[0] in THERE and leg.reference.get("kind") == THERE[leg.category[0]]


def _may_end(leg: Case, world: WorldMap) -> list[np.ndarray]:
    """Where a task may end, by the scene rule, where the map does not say."""
    from . import scene

    if not _is_its_blocks(leg):
        return []
    people = {m.name: m.model_dump(exclude_defaults=True) for m in leg.movers}
    try:
        return scene.may_end(world, leg.reference, people)
    except ValueError:
        return []


def _descent_s(robot: str, reference: dict) -> float:
    """How long a flyer takes to come down from its cruise height to a Find's `goal_z`, before it goes across."""
    from ..robots import is_kit, kit_module

    pilot = kit_module(robot).Pilot if is_kit(robot) else None
    if pilot is None or not pilot.FLYER or not {"z", "goal_z"} <= set(reference):
        return 0.0
    return max(0.0, float(reference["z"]) - float(reference["goal_z"])) / pilot.VZ_MAX


def _wait_s(reference, leg: Case, line: list[np.ndarray], at: np.ndarray) -> float:
    """How long the route reference waits for a Find's thing that is a mover: `hold_max_s` on each leg that points at
    it, as `RouteReference._blocked` has it."""
    from ..actors.kinds import footprint

    spec = next((m for m in leg.movers if m.name == leg.reference["goal_mover"]), None)
    if spec is None:
        return 0.0
    reach = footprint(spec.kind, spec.radius) + reference.clear_m
    waits = 0
    for p, q in zip(line, line[1:]):
        along = float(np.linalg.norm(q - p))
        heading = (q - p) / along
        ahead, across = float((at - p) @ heading), abs(float(heading[0] * (at - p)[1] - heading[1] * (at - p)[0]))
        waits += across < reach and ahead > 0.0 and ahead - along < reference.look_m
    return waits * reference.hold_max_s


def _people_gap(leg: Case, world: WorldMap, line: list[np.ndarray]) -> float:
    """The least distance from a way to where a mover of the case may be."""
    from . import scene

    return min((scene.haunt_gap(world, m.spots(), [np.array(line)]) for m in leg.movers
                if m.kind != "object" and m.spots()), default=math.inf)


def _way(leg: Case, world: WorldMap, seed: int, here: np.ndarray,
         speed_mps: float) -> tuple[Way, np.ndarray, list[np.ndarray]] | None:
    """One task's way from `here`, where it ends, and its corners."""
    from .references import DockReference, RouteReference
    from .references.route import go_way, way_to_thing

    category, ref = leg.category[0], leg.reference
    kind = {"route": RouteReference, "dock": DockReference}.get(ref.get("kind", "route"))
    if len(leg.category) != 1 or category not in ESTIMATED or kind is None or (category == "dock") != (
            kind is DockReference) or (category == "find") != ("goal_mover" in ref):
        return None
    reference = kind()
    reference.reset(leg, world, {"pose": np.array([*here, 0.0, 0.0])})
    if category == "find":
        at = _thing_at(leg, world, seed, ref["goal_mover"])
        if at is None:
            return None
        reference.path = way_to_thing(world, here, at, reference.approach_m)
    line = _corners(here, reference.path)
    if category == "go":
        regions = set(regions_in(leg.success))
        if len(regions) != 1:
            return None
        went = go_way(world, here, ref["goal"], regions.pop(), leg.robot.offset)
        # None: the way never enters the region
        return None if went is None else (Way(went.entered_m, went.legs),
                                          went.end(speed_mps * claim_hold_s(leg.success)), went.line)
    fixed = _descent_s(leg.robot.name, ref) + _wait_s(reference, leg, line, at) if category == "find" else 0.0
    way = Way(_length(line), len(line) - 1, dock=category == "dock", find=category == "find", fixed_s=fixed)
    return way, line[-1], line


def _corners(here: np.ndarray, path) -> list[np.ndarray]:
    """A way's corners (x, y). A waypoint the robot already stands on is no leg."""
    line = [here]
    for p in path:
        if len(path) == 1 or float(np.linalg.norm(np.asarray(p[:2]) - line[-1])) > 1e-6:
            line.append(np.asarray(p[:2], dtype=float))
    return line


def _length(line: list[np.ndarray]) -> float:
    return sum(float(np.linalg.norm(q - p)) for p, q in zip(line, line[1:]))


def _there(leg: Case, world: WorldMap, seed: int,
           here: np.ndarray) -> tuple[Way, np.ndarray | None, tuple[np.ndarray, float] | None] | None:
    """The way from `here` to where the reference's work begins; where the task ends, if the map says; and where it
    leaves a thing it put down, with that thing's half diagonal."""
    from .references.route import way_to_spot, way_to_thing

    ref, kind = leg.reference, leg.reference.get("kind")
    if not _is_its_blocks(leg):
        return None
    end = leaves = None
    if kind == "push":  # it ends wherever its last leg left it
        at = _thing_at(leg, world, seed, ref["object"])
        if at is None:
            return None
        path = way_to_thing(world, here, at, 0.0)
    elif kind == "fetch":
        found = _fetch_there(leg, world, seed, here)
        if found is None:
            return None
        path, end, leaves = found
    elif kind == "coverage":
        path = way_to_spot(world, here, ref["via"], leg.robot.offset)
    elif ref.get("target") is None:
        path = way_to_spot(world, here, ref["goal"], leg.robot.offset)
    else:  # a person
        at = _waiting_at(leg, world, seed, ref["target"])
        if at is None:
            return None
        path = way_to_thing(world, here, at, float(ref.get("standoff_m", 1.0)))
    line = _corners(here, path)
    return Way(_length(line), len(line) - 1), end, leaves


def _fetch_there(leg: Case, world: WorldMap, seed: int,
                 here: np.ndarray) -> tuple[list, np.ndarray, tuple[np.ndarray, float] | None] | None:
    """`_there` for a fetch: along the graph to its first pick's `via`, then in to the thing. It ends backed out from
    its last step (`FetchReference`)."""
    from .references.arm import FetchBlock, FetchReference

    block = FetchBlock.model_validate(leg.reference)
    objects = {o.name: o for o in leg.objects}
    stands, held, leaves = [], None, None  # each step's `via`, its turn to the target, its stand
    for step in block.steps:
        if "pick" in step:
            held = step["pick"]
            at = _thing_at(leg, world, seed, held)
            if at is None:
                return None
            step = _by_spot(leg, world, step, at)
        else:
            region = world.region(step["place"])
            at = (np.asarray(region.min[:2], dtype=float) + np.asarray(region.max[:2], dtype=float)) / 2
            held_name = held or step.get("object")
            if held_name in objects:
                leaves = (at, 0.5 * math.hypot(*objects[held_name].extent()[:2]))
        face = math.radians(float(step["face"]))
        heading = np.array([math.cos(face), math.sin(face)])
        stand = at - block.stand_m * heading
        stands.append((step["via"], stand - FetchReference.APPROACH_M * heading, stand))
    if not stands:
        return None
    via, turn, stand = stands[0]
    return [*world.path_points(here, via), turn, stand], stands[-1][1], leaves


def _apart(line: list[np.ndarray], at: np.ndarray) -> float:
    a, b = np.array(line[:-1] or line), np.array(line[1:] or line)
    ab = b - a
    along = np.clip(np.einsum("ij,ij->i", at - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
    return float(np.min(np.linalg.norm(at - (a + along[:, None] * ab), axis=1)))


def _by_spot(leg: Case, world: WorldMap, step: dict, at: np.ndarray) -> dict:
    """A pick step whose `via` or `face` is keyed by spot, read for the spot its thing lies nearest."""
    keyed = [k for k in ("via", "face") if isinstance(step.get(k), dict)]
    if not keyed:
        return step
    spots = next(o for o in leg.objects if o.name == step["pick"]).spots()
    spot = min(spots, key=lambda s: float(np.linalg.norm(world.spot(s)[:2] - at)))
    return {**step, **{k: step[k][spot] for k in keyed}}


def _waiting_at(leg: Case, world: WorldMap, seed: int, name: str) -> np.ndarray | None:
    """Where the seed puts a person who stays there until the robot comes; None for one who may have walked off."""
    from ..actors.movers import MoverSet

    spec = next((m for m in leg.movers if m.name == name), None)
    if spec is None or (spec.waits_for_robot_m <= 0 and (spec.schedule or spec.wander)):
        return None
    return np.asarray(MoverSet(leg.movers, world, seed).positions()[name][:2], dtype=float)


def _thing_at(leg: Case, world: WorldMap, seed: int, name: str) -> np.ndarray | None:
    """Where the seed puts a thing that stays where it starts."""
    from ..actors.movers import MoverSet
    from .placement import object_starts

    if any(o.name == name for o in leg.objects):
        start = object_starts(leg, world, seed).get(name)
        return None if start is None else np.array(start[:2], dtype=float)
    spec = next((m for m in leg.movers if m.name == name), None)
    if spec is None or spec.schedule or spec.wander:  # a copy of a case may have dropped its reference's thing
        return None
    return np.asarray(MoverSet(leg.movers, world, seed).positions()[name][:2], dtype=float)
