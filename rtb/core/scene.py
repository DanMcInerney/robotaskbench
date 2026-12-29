"""The scene rule: where a composed case's things may lie and its people stand, off the ways its references take.

`plan` lays out every way that each task's reference may take: one for each place its thing may lie at and each place
the robot may stand. The next task starts from where each of those ends. A thing keeps a place only if it is
THING_CLEAR_M from every way of the tasks before its own. A task is refused if a person it follows would set off, or be
driven into, before it is given, or if its way passes a thing left by a task before.

`cast` then gives each character its first haunt that is PERSON_CLEAR_M from every way and thing, or leaves it out.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from ..actors.kinds import footprint
from ..actors.movers import sets_off
from ..exits import labelled
from .references.arm import FetchBlock, FetchReference
from .case import MoverSpec, says_name
from .categories import widest_base
from .checks import regions_in
from .references.route import go_way, way_to_thing
from .vocabulary import Vocabulary
from .world import WorldMap

THING_CLEAR_M = 1.0  # from a thing's place to every way of the tasks before its own
PERSON_CLEAR_M = 1.5  # from a haunt, and the walk between its spots, to every way


@dataclass(frozen=True)
class Plan:
    ways: list[list[np.ndarray]]  # per task: every way, each an (n, 2) polyline
    places: dict[str, list[str]]  # per thing: the places kept
    lies: list[np.ndarray] = field(default_factory=list)  # where a thing lies (x, y), for every place kept
    followed: list[str] = field(default_factory=list)  # the people a task follows
    # per task: where the robot may stand once it is done, and where its thing was
    ends: list[list[tuple[np.ndarray, str | None]]] = field(default_factory=list)


@dataclass(frozen=True)
class _Way:
    """One way a reference may take, where it may leave the robot, and its thing's place before and after."""

    line: np.ndarray
    ends: list[np.ndarray]
    place: str | None = None
    leaves: np.ndarray | None = None


def lies_at(world: WorldMap, spot: str, offset=None) -> np.ndarray:
    """Where a thing lies (x, y) at a place, before the seed's jitter."""
    offset = offset or (0.0, 0.0)
    return world.spot(spot)[:2] + np.asarray(offset[spot] if isinstance(offset, dict) else offset, dtype=float)


def plan(world: WorldMap, start_xy, tasks: list[tuple[str, dict]], things: dict[str, list[str]],
         fixed: frozenset[str] | set[str] = frozenset(), people: dict[str, dict] | None = None,
         offsets: dict[str, object] | None = None) -> Plan:
    """The ways of a case's tasks from `start_xy`, and the places each thing keeps. Each of `tasks` has the label that
    a refusal of it starts with. `things` gives each thing's places
    to choose from (one in `fixed` keeps them all), and `people` the mover of each person followed."""
    people = people or {}
    start = np.asarray(start_xy, dtype=float)[:2]
    stands, earlier = [start], [start[None, :]]
    ways: list[list[np.ndarray]] = []
    places: dict[str, list[str]] = {}
    followed: list[str] = []
    ends: list[list[tuple[np.ndarray, str | None]]] = []
    left: list[tuple[int, np.ndarray]] = []  # where each task left a thing it moved

    def lies(thing: str, spot: str) -> np.ndarray:
        return lies_at(world, spot, (offsets or {}).get(thing))

    def keep(thing: str) -> None:
        if thing not in things:
            raise ValueError(f"a reference names {thing}, which the case's things lack")
        places[thing] = [s for s in things[thing]
                         if thing in fixed or _gap(lies(thing, s)[None, :], earlier) >= THING_CLEAR_M]

    for i, (label, task) in enumerate(tasks):
        with labelled(label):
            reference = task.get("reference") or {}
            thing = _thing_of(reference)
            if thing is not None and thing not in places:
                keep(thing)
            if reference.get("kind") == "track":
                followed.append(reference.get("target"))
                waits = np.array([world.spot(walk[0])[:2] for walk in _walk_choices(world, reference, people)])
                person = MoverSpec(**{"name": reference["target"], **people[reference["target"]]})
                apart = _gap(waits, earlier)
                if apart < PERSON_CLEAR_M or sets_off(apart, widest_base(), footprint(person.kind, person.radius),
                                                      person.waits_for_robot_m):
                    raise ValueError(f"{person.name} waits {apart:.2f} m from where the robot starts or from an "
                                     f"earlier task's way, and would set off, or be driven into, before this task is "
                                     f"given: start the robot farther off, or follow before the task that passes "
                                     f"there")
            regions = regions_in(task["success"]) if task.get("success") else []
            mine = [way for here in stands for way in _ways(world, here, reference, places, people, lies,
                                                            regions[0] if len(regions) == 1 else None)]
            for by, at in left:
                if any(not _leaves(way.line, at) for way in mine):
                    raise ValueError(f"its way passes within {THING_CLEAR_M:g} m of where task {by + 1} leaves its "
                                     f"thing, or ends there, and nothing keeps a reference off a thing that was "
                                     f"moved: give the task a goal farther from it, or move the thing last")
            left += [(i, at) for at in {tuple(np.round(way.leaves, 3)): way.leaves for way in mine
                                        if way.leaves is not None}.values()]
            ways.append([way.line for way in mine])
            ends.append([(end, way.place) for way in mine for end in way.ends])
            earlier += ways[-1]
            if mine:  # `compose.expand` refuses a task with no way left
                stands = list({tuple(np.round(end, 3)): end for end, _ in ends[-1]}.values())
    for thing in things:
        if thing not in places:
            keep(thing)
    return Plan(ways, places, lies=[lies(thing, s) for thing, spots in places.items() for s in spots],
                followed=followed, ends=ends)


def cast(vocabulary: Vocabulary, world: WorldMap, plan: Plan, said: tuple[str, ...] = ()) -> list[dict]:
    """The case's people and pets, as `MoverSpec` mappings. One whose name is a word of what its tasks tell an agent
    (`said`) is left out: no sentence may name a mover."""
    keep_from = [way for task in plan.ways for way in task]
    keep_from += [at[None, :] for at in plan.lies]
    taken: list[list[str]] = []
    movers = []
    for name, character in vocabulary.cast.items():
        if name in plan.followed or any(says_name(text, name) for text in said):
            continue
        for haunt in character.haunts:
            stood_on = any(len(a) == 1 and a[0] in b for other in taken for a, b in ((haunt, other), (other, haunt)))
            within = any(set(haunt) <= set(other) for other in taken)
            if stood_on or within or haunt_gap(world, haunt, keep_from) < PERSON_CLEAR_M:
                continue
            taken.append(haunt)
            mover = {"name": name, "kind": character.kind, "speed": character.speed}
            if len(haunt) == 1:
                mover["start"] = haunt[0]
            else:
                mover |= {"wander": list(haunt), "dwell_s": list(character.dwell_s)}
            if character.yield_m is not None:
                mover["yield_m"] = character.yield_m
            movers.append(mover)
            break
    return movers


def haunt_gap(world: WorldMap, spots: list[str], ways: list[np.ndarray]) -> float:
    """How near someone who keeps to `spots` may come to any of `ways`, on the walk between them too."""
    return min(_gap(walk, ways) for walk in _walks(world, spots))


def _thing_of(reference: dict) -> str | None:
    if reference.get("kind") == "fetch":
        return next((step["pick"] for step in reference.get("steps", []) if "pick" in step), None)
    if reference.get("kind") == "push":
        return reference.get("object")
    return reference.get("goal_mover")


def _ways(world: WorldMap, here: np.ndarray, reference: dict, places: dict[str, list[str]],
          people: dict[str, dict], lies, region: str | None = None) -> list[_Way]:
    """Every way the reference may take from `here`. `region` is the one its task's check names: a Go may end where the
    way enters it, or at the spot."""
    kind = reference.get("kind", "route")
    if kind in ("route", "dock") and reference.get("goal_mover") is None:
        line = _polyline(here, _along(world, here, reference.get("goal")))
        went = go_way(world, here, reference["goal"], region) if kind == "route" and region is not None else None
        return [_Way(line, [line[-1]] if went is None else [went.end(0.0), went.end(math.inf)])]
    if kind == "route":
        thing = reference["goal_mover"]
        lines = {s: _polyline(here, _to_thing(world, here, lies(thing, s), float(reference.get("approach_m", 0.7))))
                 for s in places[thing]}
        return [_Way(line, [line[-1]], s) for s, line in lines.items()]
    if kind == "push":
        if reference.get("goal") not in world.spots:
            raise ValueError(f"a reference goes to spot {reference.get('goal')!r}, which world {world.name} lacks")
        thing, goal = reference.get("object"), world.spot(reference["goal"])[:2]
        lines = {s: _polyline(here, _to_thing(world, here, lies(thing, s), 0.0), lies(thing, s), goal)
                 for s in places[thing]}
        return [_Way(line, may_end(world, reference, people), s, leaves=goal) for s, line in lines.items()]
    if kind == "fetch":
        return _fetches(world, here, reference, places, lies)
    if kind in ("coverage", "track"):
        lines = (_sweeps if kind == "coverage" else _follows)(world, here, reference, people)
        return [_Way(line, [end]) for line, end in zip(lines, may_end(world, reference, people), strict=True)]
    raise ValueError(f"the scene rule plans no reference of kind {kind!r}: give the case its `movers`, and its things "
                     f"in `objects`, and write no block beside this task")


def may_end(world: WorldMap, reference: dict, people: dict[str, dict]) -> list[np.ndarray]:
    """Where a reference may leave the robot, where its way does not say: a push at its goal's spot, a coverage at any
    corner of its floor, a track where any walk of its person stops."""
    kind = reference.get("kind")
    if kind == "push":
        return [world.spot(reference["goal"])[:2]]
    if kind == "coverage":
        lo, hi = _floor(world, reference)
        return [np.array(corner) for corner in itertools.product((lo[0], hi[0]), (lo[1], hi[1]))]
    if kind == "track":
        return [world.spot(walk[-1])[:2] for walk in _walk_choices(world, reference, people)]
    return []


def _floor(world: WorldMap, reference: dict) -> tuple[np.ndarray, np.ndarray]:
    if reference.get("region") not in world.regions:
        raise ValueError(f"a reference covers region {reference.get('region')!r}, which world {world.name} lacks")
    box = world.regions[reference["region"]]
    return np.array(box.min[:2], dtype=float), np.array(box.max[:2], dtype=float)


def _leaves(line: np.ndarray, at: np.ndarray) -> bool:
    """Whether a way gets THING_CLEAR_M from a thing left at `at`, and from then on keeps that far."""
    points = np.concatenate([np.linspace(a, b, max(2, int(float(np.linalg.norm(b - a)) / 0.05) + 1))
                             for a, b in _segments(line)])
    far = np.linalg.norm(points - at, axis=1) >= THING_CLEAR_M
    return bool(far.any() and far[int(np.argmax(far)):].all())


def _along(world: WorldMap, here: np.ndarray, spot) -> list[np.ndarray]:
    if spot not in world.spots:
        raise ValueError(f"a reference goes to spot {spot!r}, which world {world.name} lacks")
    try:
        return [p[:2] for p in world.path_points(here, spot)]
    except nx.NetworkXNoPath:
        raise ValueError(f"world {world.name} has no way for a robot to spot {spot!r}") from None


def _polyline(*parts) -> np.ndarray:
    return np.array([p for part in parts for p in (part if isinstance(part, list) else [part])], dtype=float)


def _to_thing(world: WorldMap, here: np.ndarray, target: np.ndarray, approach_m: float) -> list[np.ndarray]:
    try:
        return [p[:2] for p in way_to_thing(world, here, target, approach_m)]
    except nx.NetworkXNoPath:
        raise ValueError(f"world {world.name} has no way for a robot to a thing at {target.tolist()}") from None


def _fetches(world: WorldMap, here: np.ndarray, reference: dict, places: dict[str, list[str]], lies) -> list[_Way]:
    """A fetch's ways, one for each place its thing may lie at: to the pick and back out, and to the drop likewise."""
    block = FetchBlock.model_validate(reference)
    steps = block.steps

    def approach(target: np.ndarray, face: float) -> list[np.ndarray]:
        heading = np.array([math.cos(math.radians(face)), math.sin(math.radians(face))])
        stand = target - block.stand_m * heading
        turn = stand - FetchReference.APPROACH_M * heading
        return [turn, stand, turn]

    if len(steps) == 1 and "place" in steps[0]:
        put = steps[0]
        if put["via"] not in world.spots or put["place"] not in world.regions:
            raise ValueError(f"a fetch puts down in {put['place']!r} from {put['via']!r}, and world {world.name} "
                             f"lacks one of them")
        leaves = world.region(put["place"]).center()[:2]
        way = [here, *_along(world, here, put["via"]), *approach(leaves, float(put["face"]))]
        return [_Way(_polyline(way), [np.asarray(way[-1], dtype=float)], None, leaves=leaves)]

    if not (steps and "pick" in steps[0] and (len(steps) == 1 or (len(steps) == 2 and "place" in steps[1]))):
        raise ValueError("the scene rule plans a fetch of one pick step, one place step, or a pick and a place, and no other")
    pick = steps[0]
    by_spot = {k: pick[k] if isinstance(pick[k], dict) else dict.fromkeys(places[pick["pick"]], pick[k])
               for k in ("via", "face")}

    ways = []
    for s in places[pick["pick"]]:
        if s not in by_spot["via"]:
            continue
        way = [here, *_along(world, here, by_spot["via"][s]), *approach(lies(pick["pick"], s), float(by_spot["face"][s]))]
        leaves = None
        if len(steps) == 2:
            put = steps[1]
            if put["via"] not in world.spots or put["place"] not in world.regions:
                raise ValueError(f"a fetch puts down in {put['place']!r} from {put['via']!r}, and world {world.name} "
                                 f"lacks one of them")
            way += [world.spot(n)[:2] for n in world.route(by_spot["via"][s], put["via"])]
            leaves = world.region(put["place"]).center()[:2]
            way += approach(leaves, float(put["face"]))
        ways.append(_Way(_polyline(way), [np.asarray(way[-1], dtype=float)], s, leaves=leaves))
    return ways


def _sweeps(world: WorldMap, here: np.ndarray, reference: dict, people: dict[str, dict]) -> list[np.ndarray]:
    """A coverage's ways: over the whole floor in lanes, and on to each of its corners."""
    lo, hi = _floor(world, reference)
    sweep = reference.get("sweep", "long")
    along = 0 if sweep == "x" or (sweep == "long" and (hi - lo)[0] >= (hi - lo)[1]) else 1
    lanes = []
    across = np.linspace(lo[1 - along], hi[1 - along], int(math.ceil((hi - lo)[1 - along] / float(reference.get("lane_m", 0.22)))) + 1)
    for i, c in enumerate(across):
        for t in (lo[along], hi[along])[::1 if i % 2 == 0 else -1]:
            p = np.zeros(2)
            p[along], p[1 - along] = t, c
            lanes.append(p)
    to_via = [here, *_along(world, here, reference.get("via"))]
    return [_polyline(to_via, lanes, corner) for corner in may_end(world, reference, people)]


def _walk_choices(world: WorldMap, reference: dict, people: dict[str, dict]) -> list[tuple[str, ...]]:
    """The walks of a followed person, as spots, once for each choice the seed may make."""
    mover = people.get(reference.get("target"))
    if mover is None:
        raise ValueError(f"a reference follows {reference.get('target')}, whose walk the scene rule was not given")
    if mover.get("wander"):
        raise ValueError(f"{reference['target']} wanders, and the scene rule plans a walk by a schedule alone")
    stops = [mover["start"]] if "start" in mover else []
    stops += [spot for _, spot in mover.get("schedule") or []]
    choices = [[s] if isinstance(s, str) else list(s) for s in stops]
    unknown = sorted({s for choice in choices for s in choice if s not in world.spots})
    if unknown or not choices:
        raise ValueError(f"{reference['target']}'s walk names no spot, or one world {world.name} lacks: {unknown}")
    return list(itertools.product(*choices))


def _follows(world: WorldMap, here: np.ndarray, reference: dict, people: dict[str, dict]) -> list[np.ndarray]:
    """A track's ways: to where the person waits, then after them."""
    ways = []
    for walk in _walk_choices(world, reference, people):
        after = [world.spot(n)[:2] for a, b in zip(walk, walk[1:]) for n in world.route(a, b, walkways=True)]
        ways.append(_polyline(here, _along(world, here, walk[0]), after))
    return ways


def _walks(world: WorldMap, haunt: list[str]) -> list[np.ndarray]:
    """Where a character of this haunt may be."""
    walks = [world.spot(s)[None, :2] for s in haunt]
    for i, a in enumerate(haunt):
        for b in haunt[i + 1:]:
            walks.append(np.array([world.spot(n)[:2] for n in world.route(a, b, walkways=True)]))
    return walks


def _gap(line: np.ndarray, others: list[np.ndarray]) -> float:
    """The least distance from a polyline, or a point, to any of the others."""
    if not others:
        return math.inf
    a, b = (e[:, None] for e in _ends(line))  # (m, 1, 2) against the others' (n, 2)
    c, d = (np.concatenate(e) for e in zip(*map(_ends, others)))
    return float(_segments_apart(a, b, c, d).min())


def _ends(line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A polyline's segments, as the arrays of their two ends; a point is one of no length."""
    return (line[:-1], line[1:]) if len(line) > 1 else (line[:1], line[:1])


def _segments(line: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(zip(*_ends(line)))


def _segments_apart(a, b, c, d) -> np.ndarray:
    """The least distance between segments ab and cd in the plane, for arrays of them broadcast together."""
    def side(p, q, r) -> np.ndarray:
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    crossing = (side(a, b, c) * side(a, b, d) < 0) & (side(c, d, a) * side(c, d, b) < 0)
    ends = np.minimum(np.minimum(_point_to_segment(a, c, d), _point_to_segment(b, c, d)),
                      np.minimum(_point_to_segment(c, a, b), _point_to_segment(d, a, b)))
    return np.where(crossing, 0.0, ends)


def _point_to_segment(p, a, b) -> np.ndarray:
    ab = b - a
    n = ab[..., 0] * ab[..., 0] + ab[..., 1] * ab[..., 1]
    along = (p[..., 0] - a[..., 0]) * ab[..., 0] + (p[..., 1] - a[..., 1]) * ab[..., 1]
    t = np.clip(np.divide(along, n, out=np.zeros(np.broadcast_shapes(along.shape, n.shape)), where=n != 0.0), 0.0, 1.0)
    off = p - (a + t[..., None] * ab)
    return np.sqrt(off[..., 0] * off[..., 0] + off[..., 1] * off[..., 1])
