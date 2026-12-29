"""The blocks of a robot bolted to a station (rtb/core/stations.py), and the composer of a station's chains (`expand`).

    house@dining_arm: find:green_tin, pickup:green_tin, place:green_tin>tray

A station's chain has the station's robot, facing the way it is bolted, every thing of the station on its surface, and
no person. A Find can only be the first task, of a thing at
an `unseen` place: once the arm has moved, its camera may already look at the thing.
"""

from __future__ import annotations

import copy
import math

from ..exits import labelled
from .blocks import Block, Draft, _held
from .case import ObjectSpec
from .shortform import Asked, assembled, changed, derived, given_spots, is_block, solver
from .stations import TRAY_PLATE_M, Station, StationThing, heading

FIND_M = 0.5  # from the lens; about the arm's reach
BY_STATION = {"times": 3, "floor_s": 60, "round_s": 10}
OPTIONS = {"camera": {"hz": 5}}  # 5 pictures a second
TRAY = "tray"
LYING_M = 0.005  # how far a Place's band of heights reaches past the thing's own half sizes


def _thing(station: Station, name: str, block: str) -> StationThing:
    if name not in station.things:
        raise ValueError(f"no thing {name!r} at the station; its things: {', '.join(station.things)} (a {block} "
                         f"names one)")
    return station.things[name]


def _spots(name: str, station: Station, at, unseen: bool) -> tuple[str, ...]:
    """The spots a thing may lie at for a block: `at`'s, or all the station's places (for a Find, the unseen ones)."""
    spots = station.unseen_spots(name) if unseen else station.place_spots(name)
    if at is None:
        return tuple(spots)
    if not isinstance(at, (list, tuple)) or not at or not all(isinstance(s, str) for s in at):
        raise ValueError(f"`at` at a station lists one or more spots of its places; got {at!r}")
    stray = [s for s in at if s not in spots]
    if stray:
        raise ValueError(f"`at` names {', '.join(stray)}, which {'is' if len(stray) == 1 else 'are'} not one of the "
                         f"{'unseen ' if unseen else ''}places a {'Find' if unseen else 'thing'} may lie at here: "
                         f"{', '.join(spots)}")
    return tuple(at)


def find(name: str, station: Station, key: str, at) -> Draft:
    """Find a thing that the camera doesn't see from the arm's rest pose, and keep it in view."""
    thing = _thing(station, key, "find")
    check = {"in_view": {"entity": key, "max_m": FIND_M, "grace_s": 1}}
    return Draft({"say": f"Find {thing.say} on {station.say} and keep it in your camera's view.", "category": "find",
                  "needs_sight": True, "success": _held(check), "reference": {"kind": "station", "find": key},
                  "limit_s": 90}, thing=key, at=_spots(name, station, at, unseen=True))


def pickup(name: str, station: Station, key: str, at) -> Draft:
    thing = _thing(station, key, "pickup")
    return Draft({"say": f"Pick up {thing.say}.", "category": "pickup", "needs_sight": True,
                  "success": _held({"held": {"by": "robot", "entity": key}}),
                  "reference": {"kind": "station", "pickup": key}, "limit_s": 120},
                 thing=key, at=_spots(name, station, at, unseen=False))


def place(name: str, station: Station, key: str, target: str, at) -> Draft:
    """Put a thing in the station's tray, picked up first if the hand doesn't hold it."""
    if target != TRAY:
        raise ValueError(f"a station's Place puts a thing in its tray: `place:{key}>{TRAY}`, not `>{target}`")
    if station.tray is None:
        raise ValueError(f"station {name} has no tray for `place:{key}>{TRAY}`")
    thing = _thing(station, key, "place")
    region = station.tray_region(name)
    check = {"all": [{"inside": {"entity": key, "region": region, "z": _lying(station, key, thing)}},
                     {"at_rest": {"entity": key}}, {"not": {"contact": {"a": "robot", "b": key}}}]}
    return Draft({"say": f"Put {thing.say} in the blue tray.", "category": "place", "needs_sight": True,
                  "success": _held(check), "reference": {"kind": "station", "place": key, "tray": region},
                  "limit_s": 150}, thing=key, moves=True, at=_spots(name, station, at, unseen=False))


def _lying(station: Station, key: str, thing: StationThing) -> list[float]:
    """The heights of the thing's centre as it lies on the tray's plate, whichever way up."""
    halves = [v / 2 for v in ObjectSpec.model_validate({"name": key, "at": "x", **thing.object}).extent()]
    top = float(station.surface) + TRAY_PLATE_M
    return [round(top + min(halves) - LYING_M, 4), round(top + max(halves) + LYING_M, 4)]


STATION_BLOCKS: dict[str, Block] = {
    "find": Block("find:<thing>", find, lambda name, station: [(t,) for t in station.things], BY_STATION),
    "pickup": Block("pickup:<thing>", pickup, lambda name, station: [(t,) for t in station.things],
                    BY_STATION, "takes"),
    "place": Block("place:<thing>><place>", place, lambda name, station: [(t, TRAY) for t in station.things],
                   BY_STATION, "puts"),
}


def expand(data: dict, world, label: str, name: str, station: Station) -> dict:
    """A short form whose solver spawns at the station `name`, as the mapping `Case.model_validate` takes."""
    from .abilities import STATION

    robot, given = solver(data), given_spots(data)[0]
    yaw = robot.get("yaw", heading(station))
    if not isinstance(yaw, (int, float)) or not abs(math.remainder(yaw - heading(station), math.tau)) <= 1e-3:
        raise ValueError(f"{label}: its robot's `yaw` is {yaw!r}, and the arm at {name} is bolted facing "
                         f"{station.yaw:g} degrees: leave its `yaw` out")
    bolted = {**robot, "yaw": heading(station)}
    robots = {"robot": bolted} if "robot" in data else {"robots": [bolted if r is robot else r for r in data["robots"]]}
    held: str | None = None
    placed: dict[str, str] = {}
    places: dict[str, tuple[str, ...]] = {}  # each named thing's spots that every task so far allows
    tasks, forms = [], []
    for i, task in enumerate(data["tasks"], 1):
        if not is_block(task):
            raise ValueError(f"{label}: task {i}: a station's case names its tasks by their blocks, and this one is "
                             f"written out")
        asked = Asked.of(label, i, task, STATION, f"the arm at {name} is bolted to {station.say}")
        block = STATION_BLOCKS[asked.block]
        with labelled(asked.label):
            draft = block.draft((name, station), asked.names, at=asked.at)
            key = draft.thing
            if key in placed:
                raise ValueError(f"{key} was put in the tray by {placed[key]}, and no later task may name a thing an "
                                 f"earlier one moved: leave this task out, or put it before that one")
            if asked.block == "find":
                _out_of_sight(i, key, given.get(key, []), station.unseen_spots(name))
            held = block.leaves_in_hand(held, key, f"put it in the tray first (place:{held}>{TRAY})"
                                        + (", or leave this task out" if held == key else ""))
            if key in given and asked.at is not None:
                raise ValueError(f"`at` gives {key}'s places a second time: the case's own `objects` gave them")
            places[key] = tuple(s for s in places.get(key, draft.at) if s in draft.at)
            if not places[key]:
                raise ValueError(f"none of {key}'s places is left: this task asks {', '.join(draft.at)}, and the tasks "
                                 f"before it others")
            tasks.append(changed(draft.task, asked.changes))
        forms.append(None if "limit_from_reference" in data else block.limit_from)
        if draft.moves:
            placed[key] = asked.said
    objects = list(data.get("objects") or [])
    for key, thing in station.things.items():
        if key not in given:
            spots = places.get(key, tuple(station.place_spots(name)))
            objects.append({"name": key, **copy.deepcopy(thing.object), "at": list(spots)})
    out = {**derived(data, limit_from_reference=BY_STATION), **robots, "objects": objects}
    return assembled(out, tasks, forms, f"{label}: task 1")


def _out_of_sight(i: int, key: str, given: list[str], unseen: list[str]) -> None:
    """Refuse a Find that the arm's camera may have done already when it is given."""
    if i > 1:
        raise ValueError(f"its goal may already hold when it is given: the arm has moved, and its camera may look at "
                         f"{key} from where the task before it ended; a station's Find is its chain's first task alone: "
                         f"put it first, or leave it out")
    seen = [s for s in given if s not in unseen]
    if seen:
        raise ValueError(f"its goal may already hold when it is given: the case's own `objects` put {key} at "
                         f"{', '.join(seen)}, where the arm's camera may see it from the start; a Find's thing lies at one "
                         f"of {', '.join(unseen)}")
