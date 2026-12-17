"""How long the scripted reference takes over a task, from the map: what sets a time limit where no run is recorded.

A case may set its limit as a multiple of the reference's recorded time with the robot (`Case.limits`,
rtb/core/reference_time.py). A chain composed on the spot has no recorded run, and the flat `limit_s` it would fall
back on is the same for a room next door and the far end of the depot, for a drone and a duckling. Here the time is
worked out instead: the length of the way the reference would take, over the body's pace (`Sheet.pace`, fitted from
its recorded runs; rtb/kits/sheet.py), and what the way's shape adds: the reference stops and turns at the end of
each straight leg (`Pace.leg_s`), and a flyer's last leg to a Find's thing begins with coming down from the cruise
height to `goal_z`, before it goes across (`Pilot.toward`), at its pilot's own speed limit (`Pilot.VZ_MAX`). A Find
whose thing is one of the case's movers costs the reference's own wait for it, too (`_wait_s`).

The estimate errs long on purpose. A limit from an estimate that is too short is tighter than the one a recording
would give, and a chain ends at the first task that runs out of time; one that is too long harms nobody. So the fitted
time is multiplied by the pace's `margin`, which `rtb dev pace` works out so that no recorded task of the kit took longer
than its estimate, with headroom (rtb/testing/pace.py).

Where a person, a pet or a car of the case may come within the scene rule's clearance of the way
(`scene.PERSON_CLEAR_M`, measured as the rule measures a haunt), the task has no estimate: the reference waits for
whoever is in its way, up to its `hold_max_s` at each waypoint, and no map says for how long. A case composed by the
scene rule keeps its people that far off every way, so its tasks have one; the task after starts where the way ends
all the same.

Three blocks have an estimate, the three whose reference goes one way along the map's graph: Go, Dock and Find. The
way is the reference's own (`RouteReference.reset`, and `way_to_thing` for a Find), from where the task before it ended:

- a Go's length is to where its way first enters the region its check names, since the check holds from there on;
  the robot goes on along the way while the check's hold runs, and the next task starts from where that leaves it;
- a Dock ends at the mat's centre, where the reference stops;
- a Find ends where the reference stops, `approach_m` short of its thing, which is where the seed puts it (the
  movers' own draw, or `object_starts` for a loose object).

Every other task has no estimate of the whole (`Estimate.whole` is None): a Cover, a Push, a Carry, a Pickup, a Follow
and an Inspect take as long as a sweep, an arm or another's walk does, which no way's length says. It keeps its case's
flat `limit_s`, which is what its block was given from its tier-1 case's start, a few metres from its thing, and a
chain's task may begin 25 m from it. So the map's time for the way there, from where the
task begins to where its reference's work does, is added to its flat limit (`Estimate.there`; `Case.limits`). The
way there is the reference's own:

- a Push's to its thing, where the seed puts it (`way_to_thing` to the thing itself, as the scene rule lays a
  Push's way);
- a Carry's and a Pickup's along the graph to its first pick's `via`, then in to where the robot stands to take the
  thing, `stand_m` short of it (`FetchReference._along`, `_approach`);
- a Cover's along the graph to its area's `via`, where its sweep begins;
- a Follow's and an Inspect's to their person, `standoff_m` short (`way_to_thing`, as the track reference walks it),
  where the seed puts a person who stays there until the robot comes; an Inspect of a place, along the graph to it.

The way there is given its time whoever may come near it: with none, the task would have its flat limit alone, which is
shorter still. What a reference's hold for someone on its way costs is not counted.

The task after one with no estimate starts where that one ends, where the map places it, and it places two blocks':
a Carry and a Pickup end backed out from their last step, `stand_m` and `FetchReference.APPROACH_M` short of the
centre of the region a thing is put down in, or of the thing picked up (`FetchReference._back_out`). F2's 16 runs of
LeKiwi's Carry in drawn chains ended 0.04 to 0.12 m from there, put down or not, and 16 of its 18 picks backed out to
within 0.07 m of theirs. The others it does not place, but for three of them
the scene rule has the places they may end at (`scene.may_end`), from each of which it plans the task after:

- a Push ends behind its thing, wherever the push's last leg left it: near its goal's spot, and not at it. The two of
  F2's Pushes that brought theirs stopped 0.7 and 1.4 m from it, and a way on from the spot runs into the thing just
  left (F2's Go after the house's Push, so placed, was estimated at 53.4 s, and the reference took 67.55);
- a Cover ends anywhere on its area: each corner of it;
- a Follow ends by its person: where each walk the seed may pick stops;
- an Inspect ends where it saw its answer, and a task of another kind where nothing says.

From one of those ends to the chain's last task, each task is timed from every place the robot may stand when it is
given, and the longest counts. It only lengthens a limit: a Go's, a Dock's or a Find's is `Estimate.farthest`, whose
limit is never less than the flat one, and another block's is its `there`, on top of its flat limit. So a way counts
whoever may come near it and whatever was left on it. These tasks had their flat limit alone until 30 November 2026,
however far the way and slow the body: after a Cover and a Dock, a Microduck's Find across the street had 300 s for a
way its pace's fit, worked out and not run, gives 257.

Two kinds of task keep their flat limit alone:

- one given where nothing says the robot may stand: after an Inspect, or after a task whose reference is not its
  block's, until a task ends where the map or the scene rule says;
- a Go, a Dock or a Find from a known start that has no estimate, for one of two reasons. Someone may come near its
  way (above): whoever a later task follows counts by their whole walk, too, though they wait until it. Or its way
  runs into a thing a task before it put down, nearer the thing's middle than the robot's radius and half the thing's
  diagonal: its reference drives on into the thing and shoves it aside, which no map times (F2's depot Dock, whose way
  from where the Carry backed out runs over the box just put down, took 21.6 to 24.35 s, against an estimate of 17.6).
  The task after either starts where its way ends all the same.

A robot with no pace has no estimate at all. An estimate sets a limit and nothing else: it is never a result's
`reference_time_s`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..kits.sheet import Pace
from .case import Case
from .checks.tree import claim_hold_s, regions_in
from .world import WorldMap

ESTIMATED = ("go", "dock", "find")  # the blocks with an estimate of the whole
# Each block with none whose way there the map gives (`_there`), with the kind of reference that block's is
THERE = {"push": "push", "carry": "fetch", "pickup": "fetch", "place": "fetch", "cover": "coverage", "follow": "track",
         "inspect": "inspect"}


@dataclass(frozen=True)
class Way:
    """The reference's way over one task: how far it goes, in how many straight legs, how it ends (a Dock on the
    mat, a Find beside its thing), and what the pilot's and the reference's own code fix of a Find's end: a flyer's
    descent (`_descent_s`) and the wait for a thing the reference takes for someone in its way (`_wait_s`)."""

    length_m: float
    legs: int
    dock: bool = False
    find: bool = False
    fixed_s: float = 0.0

    def fitted_s(self, pace: Pace) -> float:
        """How long the reference takes over it by the pace's fit, with no margin."""
        t = pace.start_s + self.length_m / pace.speed_mps + pace.leg_s * (self.legs - 1)
        if self.dock:
            t += pace.dock_s
        if self.find:
            t += pace.find_s + self.fixed_s
        return t

    def time_s(self, pace: Pace) -> float:
        """The estimate: the fitted time with the pace's margin, so that it errs long."""
        return pace.margin * self.fitted_s(pace)


def pace_for(robot: str) -> Pace | None:
    """The body's pace: its kit's sheet's, or the fake plant's for its point; None for a kit whose sheet has none."""
    from ..kits import sheet_for
    from .categories import POINT

    if robot == POINT:
        from ..fake.plant import PACE

        return PACE
    sheet = sheet_for(robot)
    return None if sheet is None else sheet.pace


@dataclass(frozen=True)
class Estimate:
    """The map's times (s) for one task, each None where it gives none: `whole`, the reference's over a Go, a Dock or a
    Find from a known start, which the task's form makes its limit; `farthest`, the same from the farthest of the
    places the robot may stand, where its start is not known, whose limit is never less than the flat one; `there`,
    the reference's over the way to the thing, the area or the person of a task of another block (the longest, where
    its start is not known), which its flat limit is given on top of (`Case.limits`)."""

    whole: float | None = None
    there: float | None = None
    farthest: float | None = None


def estimates(case: Case, seed: int) -> list[Estimate]:
    """The map's times for each task of the case, with this robot on this seed (the module's text). A case with one
    task has one."""
    pace = pace_for(case.robot.name) if not case.is_multi_robot else None
    if pace is None:
        return [Estimate() for _ in case.legs()]

    def longest(ways: list[Way]) -> float | None:
        return max((float(way.time_s(pace)) for way in ways), default=None)

    return [Estimate(whole=longest(task.whole) if task.start_known else None, there=longest(task.there),
                     farthest=None if task.start_known else longest(task.whole))
            for task in _walk(case, seed, pace.speed_mps)]


def reference_estimates(case: Case, seed: int) -> list[float | None]:
    """The time (s) the case's reference is estimated to take over each of its tasks, with this robot on this seed;
    None for a task with no estimate. A case with one task has one."""
    return [e.whole for e in estimates(case, seed)]


def reference_ways(case: Case, seed: int, speed_mps: float) -> list[Way | None]:
    """The reference's way over each task of the case on this seed, each from where the one before it ended (a body
    at `speed_mps` goes on while a Go's check holds); None for a task of a block with no estimate, for every task
    after one whose end the map does not place, and for a task whose way the case's people may come near."""
    return [task.whole[0] if task.start_known and task.whole else None for task in _walk(case, seed, speed_mps)]


@dataclass(frozen=True)
class _Task:
    """One task's ways from where the robot stands when it is given: from its one known start (`start_known`: one way
    at most), or from each place the robot may stand. Over the whole of a Go, a Dock or a Find, and there of another
    block; none where the map gives none."""

    start_known: bool
    whole: list[Way]
    there: list[Way]


def _walk(case: Case, seed: int, speed_mps: float) -> list[_Task]:
    """Each task's ways, from where the task before it ended or may have, as the module's text has them."""
    from . import scene
    from .categories import footprint_radius

    world = WorldMap.load(case.world).for_seed(seed)
    stands = [np.asarray(case.robot.start(world)[:2], dtype=float)]  # none: where the robot may stand is not known
    known = True  # one place, where it does stand, and not places where it may
    radius = footprint_radius(case.robot.name) or 0.0
    left: list[tuple[np.ndarray, float]] = []  # each thing a task left, and how near the robot's middle touches it
    tasks: list[_Task] = []
    for leg in case.legs():
        task, ends, leaves = _Task(known, [], []), [], None
        for here in stands:
            if leg.category[0] in ESTIMATED:
                found = _way(leg, world, seed, here, speed_mps)
                if found is None:
                    continue
                whole, end, line = found
                if not known or (
                        # someone may be in the way: the reference waits for them, and no map says how long
                        _people_gap(leg, world, line) >= scene.PERSON_CLEAR_M - 1e-9
                        # or it runs into a thing a task before left: the reference drives on into it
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
    """Whether a task of a block with no estimate of the whole has that block's kind of reference."""
    return len(leg.category) == 1 and leg.category[0] in THERE and leg.reference.get("kind") == THERE[leg.category[0]]


def _may_end(leg: Case, world: WorldMap) -> list[np.ndarray]:
    """The places a task may end at whose end the map does not place (`scene.may_end`); none where the scene rule has
    none either: an Inspect, a task of another kind than its block's reference, a Follow of someone who wanders."""
    from . import scene

    if not _is_its_blocks(leg):
        return []
    people = {m.name: m.model_dump(exclude_defaults=True) for m in leg.movers}
    try:
        return scene.may_end(world, leg.reference, people)
    except ValueError:
        return []


def _descent_s(robot: str, reference: dict) -> float:
    """How long a flyer takes coming down from its cruise height, `z`, to a Find's `goal_z`: the drop at its pilot's
    own limit on vertical speed. The pilot stops going across while it is more than a quarter of a metre from the
    target's height and slows as it nears it (`Pilot.toward`, `Pilot.vz_to`), so this is a little over what the stop
    costs. Nothing for a body on the floor, whose pilot reads neither height."""
    from ..kits import is_kit, kit_module

    pilot = kit_module(robot).Pilot if is_kit(robot) else None
    if pilot is None or not pilot.FLYER or not {"z", "goal_z"} <= set(reference):
        return 0.0
    return max(0.0, float(reference["z"]) - float(reference["goal_z"])) / pilot.VZ_MAX


def _wait_s(reference, leg: Case, line: list[np.ndarray], at: np.ndarray) -> float:
    """How long the route reference waits for a Find's thing that is one of the case's movers (the house's ball): it
    holds for any mover on its line ahead, within `look_m` and nearer its line than the two radii and `clear_m`
    (`RouteReference._blocked`), up to `hold_max_s` at each waypoint, and its own goal is ahead of it on the last leg
    and on any leg before that points at it. The reference's own numbers, as its `reset` read them; the robot's radius
    is left out, which no sheet gives, so a leg that only grazes the thing is not counted. Nothing for a loose object,
    which the reference does not wait for."""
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
        # somewhere on this leg the thing is ahead of the robot and within its look
        waits += across < reach and ahead > 0.0 and ahead - along < reference.look_m
    return waits * reference.hold_max_s


def _people_gap(leg: Case, world: WorldMap, line: list[np.ndarray]) -> float:
    """The least distance from a way to where a person, a pet or a car of the case may be: at any spot its spec names
    and on its own way between any two of them, as the scene rule measures a haunt (`scene.haunt_gap`)."""
    from . import scene

    return min((scene.haunt_gap(world, m.spots(), [np.array(line)]) for m in leg.movers
                if m.kind != "object" and m.spots()), default=math.inf)


def _way(leg: Case, world: WorldMap, seed: int, here: np.ndarray,
         speed_mps: float) -> tuple[Way, np.ndarray, list[np.ndarray]] | None:
    """One task's way from `here`, where it ends, and its corners; None for a task of a block with no estimate."""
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
        # None: the way never enters the region, and this is not the Go the pace was fitted on
        return None if went is None else (Way(went.entered_m, went.legs),
                                          went.end(speed_mps * claim_hold_s(leg.success)), went.line)
    fixed = _descent_s(leg.robot.name, ref) + _wait_s(reference, leg, line, at) if category == "find" else 0.0
    way = Way(_length(line), len(line) - 1, dock=category == "dock", find=category == "find", fixed_s=fixed)
    return way, line[-1], line


def _corners(here: np.ndarray, path) -> list[np.ndarray]:
    """A way's corners (x, y), from where the robot stands along a path's waypoints: a waypoint the robot already
    stands on (the spot it starts at) is no leg; a way of no length at all, to where the robot is, keeps its one."""
    line = [here]
    for p in path:
        if len(path) == 1 or float(np.linalg.norm(np.asarray(p[:2]) - line[-1])) > 1e-6:
            line.append(np.asarray(p[:2], dtype=float))
    return line


def _length(line: list[np.ndarray]) -> float:
    return sum(float(np.linalg.norm(q - p)) for p, q in zip(line, line[1:]))


def _there(leg: Case, world: WorldMap, seed: int,
           here: np.ndarray) -> tuple[Way, np.ndarray | None, tuple[np.ndarray, float] | None] | None:
    """The way there of a task of a block with no estimate, from `here` to where its reference's work begins (the
    module's text); where the task ends, where the map places it (else None); and where it leaves a thing it put
    down, with the thing's half diagonal (else None). None for a task whose way there the map does not give: a
    reference of another kind than its block's, or a thing or a person the map does not place."""
    from .references.route import way_to_spot, way_to_thing

    ref, kind = leg.reference, leg.reference.get("kind")
    if not _is_its_blocks(leg):
        return None
    end = leaves = None
    if kind == "push":  # it ends behind its thing, wherever the push's last leg left it: not placed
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
    elif ref.get("target") is None:  # an Inspect of a place
        path = way_to_spot(world, here, ref["goal"], leg.robot.offset)
    else:  # a Follow's person, an Inspect's
        at = _waiting_at(leg, world, seed, ref["target"])
        if at is None:
            return None
        path = way_to_thing(world, here, at, float(ref.get("standoff_m", 1.0)))
    line = _corners(here, path)
    return Way(_length(line), len(line) - 1), end, leaves


def _fetch_there(leg: Case, world: WorldMap, seed: int,
                 here: np.ndarray) -> tuple[list, np.ndarray, tuple[np.ndarray, float] | None] | None:
    """A fetch's way to its first pick, along the graph to the pick's `via`, then turned to the thing `APPROACH_M`
    short of where it stands to take it, and in (`FetchReference._along`, `_approach`); where it ends, backed out from
    its last step, from where it stood to put a thing down (at the region's centre, `_free_spot` of an empty region)
    or to pick one up (`_back_out`); and where the last thing it put down lies, with its half diagonal. None for a
    fetch that picks nothing first, or whose thing the map does not place."""
    from .references.arm import FetchBlock, FetchReference

    block = FetchBlock.model_validate(leg.reference)
    objects = {o.name: o for o in leg.objects}
    stands, held, leaves = [], None, None  # each step's `via`, where it turns to its target, and where it stands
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
    """The least distance from a point to a way's line."""
    a, b = np.array(line[:-1] or line), np.array(line[1:] or line)
    ab = b - a
    along = np.clip(np.einsum("ij,ij->i", at - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
    return float(np.min(np.linalg.norm(at - (a + along[:, None] * ab), axis=1)))


def _by_spot(leg: Case, world: WorldMap, step: dict, at: np.ndarray) -> dict:
    """A pick step with a `via` or `face` keyed by its thing's spots read for the spot the thing lies nearest, as the
    fetch reference reads it (`FetchReference._at_spot`)."""
    keyed = [k for k in ("via", "face") if isinstance(step.get(k), dict)]
    if not keyed:
        return step
    spots = next(o for o in leg.objects if o.name == step["pick"]).spots()
    spot = min(spots, key=lambda s: float(np.linalg.norm(world.spot(s)[:2] - at)))
    return {**step, **{k: step[k][spot] for k in keyed}}


def _waiting_at(leg: Case, world: WorldMap, seed: int, name: str) -> np.ndarray | None:
    """Where the seed puts the person a Follow or an Inspect goes to, for one who stays there until the robot comes
    (`MoverSpec.waits_for_robot_m`) or never moves; None for one who may have walked off by then."""
    from ..actors.movers import MoverSet

    spec = next((m for m in leg.movers if m.name == name), None)
    if spec is None or (spec.waits_for_robot_m <= 0 and (spec.schedule or spec.wander)):
        return None
    return np.asarray(MoverSet(leg.movers, world, seed).positions()[name][:2], dtype=float)


def _thing_at(leg: Case, world: WorldMap, seed: int, name: str) -> np.ndarray | None:
    """Where the seed puts the thing a Find looks for, by the draws the episode makes; None for a thing that is not
    there on this seed or does not stay where it starts."""
    from ..actors.movers import MoverSet
    from .placement import object_starts

    if any(o.name == name for o in leg.objects):
        start = object_starts(leg, world, seed).get(name)
        return None if start is None else np.array(start[:2], dtype=float)
    spec = next((m for m in leg.movers if m.name == name), None)
    if spec is None or spec.schedule or spec.wander:  # None: a copy of a case may have dropped its reference's thing
        return None
    return np.asarray(MoverSet(leg.movers, world, seed).positions()[name][:2], dtype=float)
