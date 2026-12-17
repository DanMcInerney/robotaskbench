"""The blocks: each kind of task a case can be made of, defined once.

A block makes one task from the names a case gives it (`go:kitchen`, `find:red_toy`, `dock`, `pickup:red_cup`,
`cover:kitchen_floor`, `push:carton>front_door`, `carry:red_cup>kitchen`, `follow:occupant`) and the world's
vocabulary (rtb/core/vocabulary.py): its sentence, its category, its success check, its scripted reference and the
limit a robot gets where there is neither a recorded reference time nor an estimate from the map (with the map's time
for its way there on top, where the map gives one: rtb/core/estimate.py). The shapes are the
ones every case file wrote out by hand until 27 November 2026;
tests/test_compose.py holds every case file to them (`differences` there says where a file's task is not what its
block makes).

A block's name is its category's, by which `categories.RULES` says what a robot needs to attempt it. All else RTB reads
of a block is in its one `Block` record: a block added to `BLOCKS` (the floor's) or to `STATION_BLOCKS` (a station's,
rtb/core/station_blocks.py) is composed, named, drawn and shown with nothing else to list. Its `make` is a function
of the vocabulary, the map, the task's names and, for a block that names a thing, the places the thing may lie at in
this case (`at`; the vocabulary's when not given), and returns a `Draft`. `compose.expand` is the caller: it places
the things and the cast (rtb/core/scene.py) and lays a case's own changes over the task.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .hand import Use
from .layout import MAT
from .scene import lies_at
from .vocabulary import Pick, Thing, Vocabulary
from .world import WorldMap

HOLD_S = 2  # how long a block's check must hold
# How a route keeps clear of a mover on its line, in every block's reference that drives one (RouteReference)
ROUTE = {"clear_m": 0.15, "hold_max_s": 4}
# A block's limit from its reference's time (`LimitFromReference`): so many times the time, never under the floor. Each
# is the form the hand-written files of that block set (cases/*1-<block>.yaml, all four worlds alike).
BY_WAY = {"times": 4, "floor_s": 90, "round_s": 10}  # Go, Find, Dock: a drive or a flight along the map
BY_SWEEP = {"times": 2.5, "floor_s": 120, "round_s": 10}  # Cover
BY_PUSH = {"times": 3, "floor_s": 120, "round_s": 10}  # Push
BY_ARM = {"times": 3, "floor_s": 180, "round_s": 10}  # Carry, and Pickup, which is a Carry's first step, the same pick
BY_WALK = {"times": 2, "floor_s": 120, "round_s": 10}  # Follow: the person's walk sets the time, not the robot
# The arm's geometry in a fetch reference, as the carry cases have it for LeKiwi (cases/h1-carry.yaml says why)
ARM = {"stand_m": 0.3, "carry_fwd": 0.26, "carry_z": 0.2, "lift_m": 0.1}


@dataclass(frozen=True)
class Draft:
    """What a block makes of its names."""

    task: dict  # say, category, success, reference, limit_s, and needs_sight and brief where it has them
    things: tuple[str, ...] = ()  # the things it needs in the scene
    # the things it leaves somewhere else or in the robot's hand, and the people it leaves where they walked to: no
    # later task may name one
    moved: tuple[str, ...] = ()
    at: tuple[str, ...] = ()  # of the places its thing was given, those this task can be done at
    people: tuple[str, ...] = ()  # the people of the vocabulary it needs in the scene (a Follow's)
    found: tuple[str, ...] = ()  # the things it leaves the robot beside, knowing where they are (a Find's)
    covered: str | None = None  # the region it has gone over (a Cover's), which no later task need go over again
    # The region its check has the robot inside (a Go's, a Dock's): given to a robot already there, it is done
    robot_in: str | None = None
    # The region its check has its thing at rest in, however it came there (a Push's): a thing lying there is done
    thing_in: str | None = None


@dataclass(frozen=True)
class Block:
    """One block of a setting: how a task is made of its names there (`make(*where, names, at=)`), its every naming
    there (`named(*where)`), its limit from its reference's time (a `LimitFromReference` mapping), and what its task
    does with the robot's hand (rtb/core/hand.py). `where` is a world's vocabulary and map on the floor, and a
    station's name and the station at one."""

    make: Callable[..., Draft]
    named: Callable[..., list[tuple[str, ...]]]
    limit_from: dict
    hand: Use = Use.KEEPS


def nameable(blocks: dict[str, Block], *where) -> dict[str, list[tuple[str, ...]]]:
    """Each block's every naming in a world or at a station (`Block.named`); a block with none there is left out. What
    a sentence can say is not what composes: the composer decides that of a whole chain (`compose.expand`), and the
    chain sampler (rtb/core/chains.py) draws from these."""
    return {name: named for name, block in blocks.items() if (named := block.named(*where))}


# What an agent is told of a Cover besides its sentence, as every Cover file tells it
STRIPS = ("A robot on the floor covers a strip about 30 cm wide under its middle as it drives. A flying one covers a "
          "strip about 60 cm wide below it while it flies between half a metre and two metres up.")
# A Follow's `follows` leaf, but for what the person's own walk changes of it (`Person.check`)
FOLLOWS = {"band": [0.3, 2.5], "share": 0.8, "min_s": 16, "lost_s": 8}


def _held(check: dict, seconds: float = HOLD_S) -> dict:
    return {"held_for": {"seconds": seconds, "check": check}}


def _route(vocabulary: Vocabulary, **keys) -> dict:
    """A reference that drives a route, at the flyers' cruise height where the world gives one."""
    z = {} if vocabulary.cruise_z is None else {"z": vocabulary.cruise_z}
    return {**keys, **z, **ROUTE}


def _names(block: str, names: tuple[str, ...], takes: str) -> tuple[str, ...]:
    want = takes.count("<")
    if len(names) != want:
        raise ValueError(f"a {block} is written `{block}{takes}`, with {want or 'no'} name{'s' if want != 1 else ''}; "
                         f"got {len(names)}")
    return names


def _no_places(block: str, at) -> None:
    if at is not None:
        raise ValueError(f"a {block} names no thing, so it takes no `at`")


def places_of(thing: Thing, at, world: WorldMap) -> dict[str, Pick | None]:
    """The places a thing may lie at in a case, each with its pick (None: it cannot be picked up there): the
    vocabulary's; or `at`, a list of spots, each with the vocabulary's pick for it, or a mapping that gives each spot
    its own, as `Thing.at` does."""
    own = thing.at if isinstance(thing.at, dict) else dict.fromkeys(thing.at)
    if at is None:
        places = dict(own)
    elif isinstance(at, dict):
        places = {s: p if p is None or isinstance(p, Pick) else Pick.model_validate(p) for s, p in at.items()}
    elif isinstance(at, (list, tuple)) and all(isinstance(s, str) for s in at):
        places = {s: own.get(s) for s in at}
    else:
        raise ValueError(f"`at` is a list of spots, or a mapping of each spot to its pick; got {at!r}")
    unknown = sorted(s for s, p in places.items() if s not in world.spots or (p and p.via not in world.spots))
    if unknown:
        raise ValueError(f"`at` names a place whose spot, or whose pick's, world {world.name} lacks: {', '.join(unknown)}")
    return places


def go(vocabulary: Vocabulary, world: WorldMap, names: tuple[str, ...], at=None) -> Draft:
    """`go:<place>`: reach a named place and stop there."""
    (place,) = _names("go", names, ":<place>")
    _no_places("go", at)
    say, region, spot = vocabulary.place(place, world)
    return Draft({"say": f"Go to {say}.", "category": "go",
                  "success": _held({"inside": {"entity": "robot", "region": region}}),
                  "reference": _route(vocabulary, kind="route", goal=spot), "limit_s": 300}, robot_in=region)


def find(vocabulary: Vocabulary, world: WorldMap, names: tuple[str, ...], at=None) -> Draft:
    """`find:<thing>`: find a thing the seed has put at one of its places, and stop next to it, seeing it. The
    reference reads where it is (`goal_mover`); its `goal` only names a spot for the cheaters, the first of the places."""
    (name,) = _names("find", names, ":<thing>")
    thing = vocabulary.thing(name, world)
    if thing.near_m is None:
        raise ValueError(f"nothing says how {name} is found: a Find names a thing that gives `near_m` and "
                         f"`approach_m` in the world's `vocabulary`; those of world {world.name} that do: "
                         f"{', '.join(sorted(k for k, t in vocabulary.things.items() if t.near_m is not None)) or 'none'}")
    places = list(places_of(thing, at, world))
    if not places:
        raise ValueError(f"none of {name}'s places is left")
    goal_z = {} if thing.goal_z is None else {"goal_z": thing.goal_z}
    check = {"all": [{"near": {"a": "robot", "b": name, "d": thing.near_m, "xy": True}},
                     {"in_view": {"entity": name, "grace_s": 1}}]}
    reference = _route(vocabulary, kind="route", goal=places[0], goal_mover=name, approach_m=thing.approach_m, **goal_z)
    return Draft({"say": f"Find {thing.say} and stop next to it.", "category": "find", "needs_sight": True,
                  "success": _held(check), "reference": reference, "limit_s": 300}, things=(name,), at=tuple(places),
                 found=(name,))


def dock(vocabulary: Vocabulary, world: WorldMap, names: tuple[str, ...], at=None) -> Draft:
    """`dock`: end at rest on the world's mat; a flyer lands on it."""
    _names("dock", names, "")
    _no_places("dock", at)
    if MAT not in world.regions:
        raise ValueError(f"world {world.name} has no mat to dock on (its layout's `mat`)")
    check = {"all": [{"inside": {"entity": "robot", "region": MAT}}, {"parked": {"entity": "robot"}}]}
    return Draft({"say": "Go to the orange mat and stop on it; if you fly, land on it.", "category": "dock",
                  "success": _held(check), "reference": _route(vocabulary, kind="dock", goal=MAT), "limit_s": 300},
                 robot_in=MAT)


def pickup(vocabulary: Vocabulary, world: WorldMap, names: tuple[str, ...], at=None) -> Draft:
    """`pickup:<thing>`: pick a thing up and hold it. The reference is a fetch of one pick step, which approaches the
    thing as the pick of the place it lies at says, so the thing lies only at places that have a pick. It ends in the
    robot's hand: the task moves it."""
    (name,) = _names("pickup", names, ":<thing>")
    thing = vocabulary.thing(name, world)
    picks = _picks(name, thing, at, world)
    return Draft({"say": f"Pick up {thing.say}.", "category": "pickup", "needs_sight": True,
                  "success": _held({"held": {"by": "robot", "entity": name}}),
                  "reference": {"kind": "fetch", **ARM, "steps": [_pick_step(name, picks)]}, "limit_s": 180},
                 things=(name,), moved=(name,), at=tuple(picks))


def _picks(name: str, thing: Thing, at, world: WorldMap) -> dict[str, Pick]:
    """The places an arm can take a thing from, of those it may lie at, each with its pick."""
    if thing.object is None:
        raise ValueError(f"{name} is a mover, and only a loose object can be held (the `held` check): an arm takes "
                         f"no mover")
    places = places_of(thing, at, world)
    picks = {s: p for s, p in places.items() if p is not None}
    if not picks:
        raise ValueError(f"{name} has no pick at any place left ({', '.join(places) or 'none is left'}): the "
                         f"vocabulary gives a pick, a `via` and a `face`, for each place an arm can take it from")
    return picks


def _pick_step(name: str, picks: dict[str, Pick]) -> dict:
    """A fetch reference's pick step: its `via` and `face` for each place the thing may lie at, or, of a thing with
    one place, that place's alone, as the carry files write it."""
    if len(picks) == 1:
        (pick,) = picks.values()
        return {"pick": name, "via": pick.via, "face": pick.face}
    return {"pick": name, "via": {s: p.via for s, p in picks.items()}, "face": {s: p.face for s, p in picks.items()}}


def cover(vocabulary: Vocabulary, world: WorldMap, names: tuple[str, ...], at=None) -> Draft:
    """`cover:<area>`: pass over a floor, on it or from the air. The check is met by a floor pass or by an aerial one,
    and a robot counts only on the pass its height fits; the reference sweeps the floor in lanes from the area's
    `via`, a flyer by its `flight` block, each as the area's own `reference` changes it."""
    (name,) = _names("cover", names, ":<area>")
    _no_places("cover", at)
    if name not in vocabulary.areas:
        raise ValueError(f"no area {name!r} in world {world.name}; its areas: "
                         f"{', '.join(sorted(vocabulary.areas)) or 'none'}")
    area = vocabulary.areas[name]
    region = area.region or name
    passed = {"entity": "robot", "region": region, "fraction": 0.6}
    check = {"any": [{"covered": {**passed, "width_m": 0.3}},
                     {"covered": {**passed, "width_m": 0.6, "min_z": 0.5, "max_z": 2.0}}]}
    reference = {"kind": "coverage", "region": region, "via": area.via, "sweep": "x",
                 "lane_m": area.lane_m, "clear_m": 0.06, "top_m": 0.15, **area.reference}
    return Draft({"say": f"Go over {area.say}.", "category": "cover", "brief": {"text": STRIPS}, "success": check,
                  "reference": reference, "limit_s": 540}, covered=region)


def push(vocabulary: Vocabulary, world: WorldMap, names: tuple[str, ...], at=None) -> Draft:
    """`push:<thing>><place>`: push a thing along the floor until it lies at rest in a place. The task moves it."""
    name, place = _names("push", names, ":<thing>><place>")
    thing = vocabulary.thing(name, world)
    if thing.object is None:
        raise ValueError(f"{name} is a mover, and the push reference pushes a loose object: no push of it")
    if not thing.push:
        raise ValueError(f"nothing says {name} can be pushed: a Push names a thing that gives `push: true` in the "
                         f"world's `vocabulary`; those of world {world.name} that do: "
                         f"{', '.join(sorted(k for k, t in vocabulary.things.items() if t.push)) or 'none'}")
    places = list(places_of(thing, at, world))
    if not places:
        raise ValueError(f"none of {name}'s places is left")
    say, region, spot = vocabulary.place(place, world)
    check = {"all": [{"inside": {"entity": name, "region": region}}, {"at_rest": {"entity": name}}]}
    return Draft({"say": f"Push {thing.say} to {say}.", "category": "push", "needs_sight": True,
                  "success": _held(check, 3), "reference": {"kind": "push", "object": name, "goal": spot},
                  "limit_s": 240}, things=(name,), moved=(name,), at=tuple(places), thing_in=region)


def carry(vocabulary: Vocabulary, world: WorldMap, names: tuple[str, ...], at=None) -> Draft:
    """`carry:<thing>><place>`: pick a thing up, bring it to a place and set it down there. Delivered is the thing in
    the place's region, on the floor (its centre 2 to 5 cm up: standing, or on its side), still and let go, having been
    lifted (its centre 6 cm up or more) at some time in a room its way passes: brought, not shoved there along the
    floor. The reference is a fetch of the thing's pick and the place's `drop`. The task moves the thing."""
    name, place = _names("carry", names, ":<thing>><place>")
    thing = vocabulary.thing(name, world)
    say, region, _ = vocabulary.place(place, world)
    drop = vocabulary.places[place].drop if place in vocabulary.places else None
    if drop is None:
        raise ValueError(f"place {place!r} in world {world.name} has no `drop`, where and how a thing carried there "
                         f"is put down: no carry to it")
    picks = _picks(name, thing, at, world)
    lifted = [{"inside": {"entity": name, "region": room, "z": [0.06, 1.5]}}
              for room in _rooms_between(world, thing, picks, drop)]
    check = {"all": [{"inside": {"entity": name, "region": region, "z": [0.02, 0.05]}}, {"at_rest": {"entity": name}},
                     {"not": {"contact": {"a": "robot", "b": name}}},
                     {"ever": lifted[0] if len(lifted) == 1 else {"any": lifted}}]}
    steps = [_pick_step(name, picks), {"place": drop.region, "via": drop.via, "face": drop.face, "set_down": True}]
    return Draft({"say": f"Bring {thing.say} to {say} and put it down there.", "category": "carry",
                  "needs_sight": True, "success": _held(check),
                  "reference": {"kind": "fetch", **ARM, "steps": steps}, "limit_s": 300},
                 things=(name,), moved=(name,), at=tuple(picks))


def place(vocabulary: Vocabulary, world: WorldMap, names: tuple[str, ...], at=None, *, holding: bool = False) -> Draft:
    """`place:<thing>><place>`: put a thing down at a named place (floor or surface) and let go of it. Works both
    while holding `<thing>` (following `pickup:<thing>`) and from an empty hand (picks it up first). Unified with
    station `place:<thing>>tray`."""
    from .case import ObjectSpec

    name, dest = _names("place", names, ":<thing>><place>")
    thing = vocabulary.thing(name, world)
    say, region, _ = vocabulary.place(dest, world)
    drop = vocabulary.places[dest].drop if dest in vocabulary.places else None
    if drop is None:
        raise ValueError(f"place {dest!r} in world {world.name} has no `drop`, where and how a thing placed there "
                         f"is put down: no place to it")
    picks = _picks(name, thing, at, world)
    box = world.region(region)
    floor = float(box.min[2]) if len(box.min) > 2 else 0.0
    halves = [v / 2 for v in ObjectSpec.model_validate({"name": name, "at": "x", **(thing.object or {})}).extent()]
    z_band = [round(max(0.0, floor + min(halves) - 0.015), 4), round(floor + max(halves) + 0.015, 4)]
    base_checks = [{"inside": {"entity": name, "region": region, "z": z_band}},
                   {"at_rest": {"entity": name}},
                   {"not": {"contact": {"a": "robot", "b": name}}}]
    place_step = {"place": drop.region, "object": name, "via": drop.via, "face": drop.face, "set_down": True}
    if holding:
        check = {"all": base_checks}
        steps = [place_step]
    else:
        lifted = [{"inside": {"entity": name, "region": room, "z": [0.06, 1.5]}}
                  for room in _rooms_between(world, thing, picks, drop)]
        check = {"all": [*base_checks, {"ever": lifted[0] if len(lifted) == 1 else {"any": lifted}}]}
        steps = [_pick_step(name, picks), place_step]
    return Draft({"say": f"Put {thing.say} in {say}.", "category": "place",
                  "needs_sight": True, "success": _held(check),
                  "reference": {"kind": "fetch", **ARM, "steps": steps}, "limit_s": 300},
                 things=(name,), moved=(name,), at=tuple(picks))


def _rooms_between(world: WorldMap, thing: Thing, picks: dict[str, Pick], drop) -> list[str]:
    """The rooms of the layout a carried thing passes, in the order it first enters them: from each place it may lie
    at, to that place's pick's `via`, along the graph to the drop's `via`, and to the drop's region. Each is a region
    of the map, which a check can name."""
    rooms: list[str] = []
    for spot, pick in picks.items():
        lying = lies_at(world, spot, (thing.object or {}).get("offset"))
        way = [lying, *(world.spot(n)[:2] for n in world.route(pick.via, drop.via)),
               world.region(drop.region).center()[:2]]
        for a, b in zip(way, way[1:]):
            for p in np.linspace(a, b, max(2, int(float(np.linalg.norm(b - a)) / 0.05) + 1)):
                room = world.room_of(p)
                if room is not None and room not in rooms:
                    rooms.append(room)
    lacking = [room for room in rooms if room not in world.regions]
    if lacking or not rooms:
        raise ValueError(f"the way from pick to drop passes {', '.join(lacking) or 'no room of the layout'}: a carry's "
                         f"check names each room on the way as a region, and world {world.name} has none of that name")
    return rooms


def follow(vocabulary: Vocabulary, world: WorldMap, names: tuple[str, ...], at=None) -> Draft:
    """`follow:<person>`: keep with a person who waits for the robot and then walks, and wait where they stop. The
    sentence is the person's own, whole: each world describes its person in its own way. The person has walked when
    the task is over: the task moves them, and none after it may follow them again."""
    (name,) = _names("follow", names, ":<person>")
    _no_places("follow", at)
    if name not in vocabulary.people:
        raise ValueError(f"no person {name!r} to follow in world {world.name}; its people: "
                         f"{', '.join(sorted(vocabulary.people)) or 'none'}")
    person = vocabulary.people[name]
    check = {"all": [{"follows": {"a": "robot", "b": name, **FOLLOWS, **person.check}},
                     {"at_rest": {"entity": name, "speed": 0.05}}, {"near": {"a": "robot", "b": name, "d": 2.5}},
                     {"at_rest": {"entity": "robot", "speed": 0.1}}]}
    return Draft({"say": person.say, "category": "follow", "needs_sight": True, "success": _held(check, 5),
                  "reference": {"kind": "track", "target": name, **person.reference}, "limit_s": 300},
                 people=(name,), moved=(name,))


def _picked(vocabulary: Vocabulary) -> list[str]:
    """The loose things an arm can take from a place of theirs."""
    return [t for t, x in vocabulary.things.items() if x.object is not None and x.picks()]


# The floor's blocks. A block's namings are by what each entry of the world's vocabulary says of itself, as the block
# reads it: a Find's thing gives a Find's distances; a Dock needs the layout's mat; a Pickup's and a Carry's thing is
# loose and has a pick; a Push's is loose and marked for pushing; a Carry's place has a `drop`.
BLOCKS: dict[str, Block] = {
    "go": Block(go, lambda words, world: [(p,) for p in words.places], BY_WAY),
    "find": Block(find, lambda words, world: [(t,) for t, x in words.things.items() if x.near_m is not None], BY_WAY),
    "dock": Block(dock, lambda words, world: [()] if MAT in world.regions else [], BY_WAY),
    "pickup": Block(pickup, lambda words, world: [(t,) for t in _picked(words)], BY_ARM, Use.TAKES),
    "cover": Block(cover, lambda words, world: [(a,) for a in words.areas], BY_SWEEP),
    "push": Block(push, lambda words, world: [(t, p) for t, x in words.things.items()
                                              if x.push and x.object is not None for p in words.places], BY_PUSH),
    "carry": Block(carry, lambda words, world: [(t, p) for t in _picked(words)
                                                for p, e in words.places.items() if e.drop is not None],
                   BY_ARM, Use.PUTS),
    "place": Block(place, lambda words, world: [(t, p) for t in _picked(words)
                                                for p, e in words.places.items() if e.drop is not None],
                   BY_ARM, Use.PUTS),
    "follow": Block(follow, lambda words, world: [(p,) for p in words.people], BY_WALK),
}
