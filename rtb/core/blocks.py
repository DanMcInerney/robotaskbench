"""The blocks: each kind of task a case can be made of, defined once.

A block makes one task from the names a case gives it (`go:kitchen`, `carry:red_cup>kitchen`) and the world's
vocabulary. Its name is its category's. One added to `BLOCKS` (the floor's) or `STATION_BLOCKS` needs listing nowhere
else. `at` is the places its thing may lie at in this case; the vocabulary's when not given.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from .scene import lies_at
from .vocabulary import Pick, Thing, Vocabulary
from .world import WorldMap

HOLD_S = 2  # a block's check must hold this long
ROUTE = {"clear_m": 0.15, "hold_max_s": 4}  # how a route keeps clear of a mover on its line
# A block's limit from its reference's time (`LimitFromReference`).
BY_WAY = {"times": 4, "floor_s": 90, "round_s": 10}  # Go, Find, Dock
BY_SWEEP = {"times": 2.5, "floor_s": 120, "round_s": 10}
BY_PUSH = {"times": 3, "floor_s": 120, "round_s": 10}
BY_ARM = {"times": 3, "floor_s": 180, "round_s": 10}  # Carry, Pickup
BY_WALK = {"times": 2, "floor_s": 120, "round_s": 10}  # Follow, whose time is the person's walk
# LeKiwi's arm in a fetch reference (cases/h1-carry.yaml says why)
ARM = {"stand_m": 0.3, "carry_fwd": 0.26, "carry_z": 0.2, "lift_m": 0.1}


@dataclass(frozen=True)
class Draft:
    task: dict  # say, category, success, reference, limit_s, and needs_sight and brief where it has them
    thing: str | None = None  # it needs in the scene
    at: tuple[str, ...] = ()  # the places of its thing that this task can use
    person: str | None = None  # it needs in the scene
    moves: bool = False  # it leaves its thing or person elsewhere: no later task may name it
    does: str | None = None  # what is done for good after it, `found red_toy`: a later task that asks it is refused
    robot_in: str | None = None  # a robot already there has done the task
    thing_in: str | None = None  # a thing already there makes it done


@dataclass(frozen=True)
class Block:
    """A block as it is `written` (`go:<place>`), how its task is made (`make`), every naming it can have (`named`),
    its limit form, and what it does with the hand. Both functions take first where they are: the world's vocabulary and
    map, or a station's name and the station."""

    written: str
    make: Callable[..., Draft]
    named: Callable[..., list[tuple[str, ...]]]
    limit_from: dict
    hand: Literal["takes", "carries", "puts"] | None = None  # `takes` ends holding its thing; `puts` may start so

    def draft(self, where: tuple, names: tuple[str, ...], at=None, **more) -> Draft:
        """Its task of these names, with the places `at` for its thing, or the world's own."""
        block, _, _ = self.written.partition(":")
        want = self.written.count("<")
        if len(names) != want:
            raise ValueError(f"a {block} is written `{self.written}`, with {want or 'no'} "
                             f"name{'s' if want != 1 else ''}; got {len(names)}")
        if "<thing>" in self.written:
            more["at"] = at
        elif at is not None:
            raise ValueError(f"a {block} names no thing, so it takes no `at`")
        return self.make(*where, *names, **more)

    def leaves_in_hand(self, held: str | None, thing: str | None, otherwise: str) -> str | None:
        """What the hand holds after it, of `held` before it. A ValueError says what to do instead: `otherwise`."""
        if self.hand is None:
            return held
        if held is not None and not (self.hand == "puts" and thing == held):
            raise ValueError(f"the hand holds {held}, and takes one thing at a time: {otherwise}")
        return thing if self.hand == "takes" else None


def nameable(blocks: dict[str, Block], *where) -> dict[str, list[tuple[str, ...]]]:
    """Each block's every naming there. The composer still judges whole chains (`compose.expand`)."""
    return {name: named for name, block in blocks.items() if (named := block.named(*where))}


# what an agent is told of a Cover besides its sentence
STRIPS = ("A robot on the floor covers a strip about 30 cm wide under its middle as it drives. A flying one covers a "
          "strip about 60 cm wide below it while it flies between half a metre and two metres up.")
# a Follow's `follows` leaf, which a person's `check` changes
FOLLOWS = {"band": [0.3, 2.5], "share": 0.8, "min_s": 16, "lost_s": 8}


def _held(check: dict, seconds: float = HOLD_S) -> dict:
    return {"held_for": {"seconds": seconds, "check": check}}


def _route(vocabulary: Vocabulary, **keys) -> dict:
    z = {} if vocabulary.cruise_z is None else {"z": vocabulary.cruise_z}
    return {**keys, **z, **ROUTE}


def places_of(thing: Thing, at, world: WorldMap) -> dict[str, Pick | None]:
    """The places a thing may lie at in a case, each with its pick (None: it cannot be picked up there)."""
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


def go(vocabulary: Vocabulary, world: WorldMap, place: str) -> Draft:
    """Reach a place and stop there."""
    say, region, spot = vocabulary.place(place, world)
    return Draft({"say": f"Go to {say}.", "category": "go",
                  "success": _held({"inside": {"entity": "robot", "region": region}}),
                  "reference": _route(vocabulary, kind="route", goal=spot), "limit_s": 300}, robot_in=region)


def find(vocabulary: Vocabulary, world: WorldMap, name: str, at) -> Draft:
    """Find a thing and stop next to it, seeing it. The reference's `goal` is only for the cheaters."""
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
                  "success": _held(check), "reference": reference, "limit_s": 300},
                 thing=name, at=tuple(places), does=f"found {name}")


def dock(vocabulary: Vocabulary, world: WorldMap) -> Draft:
    """End at rest on the world's mat."""
    if "mat" not in world.regions:
        raise ValueError(f"world {world.name} has no mat to dock on (a region and a spot named `mat`)")
    check = {"all": [{"inside": {"entity": "robot", "region": "mat"}}, {"parked": {"entity": "robot"}}]}
    return Draft({"say": "Go to the orange mat and stop on it; if you fly, land on it.", "category": "dock",
                  "success": _held(check), "reference": _route(vocabulary, kind="dock", goal="mat"), "limit_s": 300},
                 robot_in="mat")


def pickup(vocabulary: Vocabulary, world: WorldMap, name: str, at) -> Draft:
    """Pick a thing up and hold it. It lies only at places that have a pick."""
    thing = vocabulary.thing(name, world)
    picks = _picks(name, thing, at, world)
    return Draft({"say": f"Pick up {thing.say}.", "category": "pickup", "needs_sight": True,
                  "success": _held({"held": {"by": "robot", "entity": name}}),
                  "reference": {"kind": "fetch", **ARM, "steps": [_pick_step(name, picks)]}, "limit_s": 180},
                 thing=name, at=tuple(picks), moves=True)


def _picks(name: str, thing: Thing, at, world: WorldMap) -> dict[str, Pick]:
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
    """A fetch reference's pick step: one `via` and `face`, or one for each place."""
    if len(picks) == 1:
        (pick,) = picks.values()
        return {"pick": name, "via": pick.via, "face": pick.face}
    return {"pick": name, "via": {s: p.via for s, p in picks.items()}, "face": {s: p.face for s, p in picks.items()}}


def cover(vocabulary: Vocabulary, world: WorldMap, name: str) -> Draft:
    """Pass over a floor, on it or from the air; the check takes either."""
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
                  "reference": reference, "limit_s": 540}, does=f"covered {region}")


def push(vocabulary: Vocabulary, world: WorldMap, name: str, place: str, at) -> Draft:
    """Push a thing along the floor until it lies at rest in a place."""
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
                  "limit_s": 240}, thing=name, at=tuple(places), moves=True, thing_in=region)


def carry(vocabulary: Vocabulary, world: WorldMap, name: str, place: str, at) -> Draft:
    """Bring a thing to a place and set it down: at the end its centre is 2 to 5 cm up, standing or on its side."""
    return _set_down("carry", "Bring {} to {} and put it down there.", vocabulary, world, name, place, at,
                     z=[0.02, 0.05])


def place(vocabulary: Vocabulary, world: WorldMap, name: str, place: str, at, holding: bool = False) -> Draft:
    """Put a thing down and let go of it. With `holding` it is in the hand already."""
    return _set_down("place", "Put {} in {}.", vocabulary, world, name, place, at, holding=holding)


def _set_down(block: str, say: str, vocabulary: Vocabulary, world: WorldMap, name: str, place: str, at,
              z: list[float] | None = None, holding: bool = False) -> Draft:
    """The task of a thing put down in a place. `z`: how high its centre may lie, by its own size if not given. One that
    isn't in the hand yet must have been 6 cm up in some room on its way, so that it wasn't shoved there."""
    from .case import ObjectSpec

    thing = vocabulary.thing(name, world)
    said, region, _ = vocabulary.place(place, world)
    drop = vocabulary.places[place].drop if place in vocabulary.places else None
    if drop is None:
        raise ValueError(f"place {place!r} in world {world.name} has no `drop`, where and how a thing is put down "
                         f"there: no {block} to it")
    picks = _picks(name, thing, at, world)
    if z is None:
        box = world.region(region)
        floor = float(box.min[2]) if len(box.min) > 2 else 0.0
        halves = [v / 2 for v in ObjectSpec.model_validate({"name": name, "at": "x", **thing.object}).extent()]
        z = [round(max(0.0, floor + min(halves) - 0.015), 4), round(floor + max(halves) + 0.015, 4)]
    checks = [{"inside": {"entity": name, "region": region, "z": z}}, {"at_rest": {"entity": name}},
              {"not": {"contact": {"a": "robot", "b": name}}}]
    steps = [{"place": drop.region, **({"object": name} if block == "place" else {}), "via": drop.via,
              "face": drop.face, "set_down": True}]
    if not holding:
        lifted = [{"inside": {"entity": name, "region": room, "z": [0.06, 1.5]}}
                  for room in _rooms_between(world, thing, picks, drop)]
        checks.append({"ever": lifted[0] if len(lifted) == 1 else {"any": lifted}})
        steps.insert(0, _pick_step(name, picks))
    return Draft({"say": say.format(thing.say, said), "category": block, "needs_sight": True,
                  "success": _held({"all": checks}), "reference": {"kind": "fetch", **ARM, "steps": steps},
                  "limit_s": 300}, thing=name, at=tuple(picks), moves=True)


def _rooms_between(world: WorldMap, thing: Thing, picks: dict[str, Pick], drop) -> list[str]:
    """The rooms a carried thing passes, in order, from every place it may lie at."""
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
        raise ValueError(f"the way from pick to drop passes {', '.join(lacking) or 'no room of the world'}: a carry's "
                         f"check names each room on the way as a region, and world {world.name} has none of that name")
    return rooms


def follow(vocabulary: Vocabulary, world: WorldMap, name: str) -> Draft:
    """Keep with a person who waits for the robot and then walks, and wait where they stop."""
    if name not in vocabulary.people:
        raise ValueError(f"no person {name!r} to follow in world {world.name}; its people: "
                         f"{', '.join(sorted(vocabulary.people)) or 'none'}")
    person = vocabulary.people[name]
    check = {"all": [{"follows": {"a": "robot", "b": name, **FOLLOWS, **person.check}},
                     {"at_rest": {"entity": name, "speed": 0.05}}, {"near": {"a": "robot", "b": name, "d": 2.5}},
                     {"at_rest": {"entity": "robot", "speed": 0.1}}]}
    return Draft({"say": person.say, "category": "follow", "needs_sight": True, "success": _held(check, 5),
                  "reference": {"kind": "track", "target": name, **person.reference}, "limit_s": 300},
                 person=name, moves=True)


def _all_places(words: Vocabulary, world: WorldMap) -> list[tuple[str, ...]]:
    return [(p,) for p in words.places]


def _all_picked(words: Vocabulary, world: WorldMap) -> list[tuple[str, ...]]:
    return [(t,) for t, thing in words.things.items() if thing.object is not None and thing.picks()]


def _all_put_down(words: Vocabulary, world: WorldMap) -> list[tuple[str, ...]]:
    return [(*t, p) for t in _all_picked(words, world) for p, there in words.places.items() if there.drop is not None]


BLOCKS: dict[str, Block] = {
    "go": Block("go:<place>", go, _all_places, BY_WAY),
    "find": Block("find:<thing>", find,
                  lambda words, world: [(t,) for t, x in words.things.items() if x.near_m is not None], BY_WAY),
    "dock": Block("dock", dock, lambda words, world: [()] if "mat" in world.regions else [], BY_WAY),
    "pickup": Block("pickup:<thing>", pickup, _all_picked, BY_ARM, "takes"),
    "cover": Block("cover:<area>", cover, lambda words, world: [(a,) for a in words.areas], BY_SWEEP),
    "push": Block("push:<thing>><place>", push,
                  lambda words, world: [(t, *p) for t, x in words.things.items() if x.push and x.object is not None
                                        for p in _all_places(words, world)], BY_PUSH),
    "carry": Block("carry:<thing>><place>", carry, _all_put_down, BY_ARM, "carries"),
    "place": Block("place:<thing>><place>", place, _all_put_down, BY_ARM, "puts"),
    "follow": Block("follow:<person>", follow, lambda words, world: [(p,) for p in words.people], BY_WALK),
}
