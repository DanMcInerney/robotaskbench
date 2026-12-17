"""A station's blocks: the tasks a robot bolted to a station does there (rtb/core/abilities.py says which robot works
where), each made from the station (rtb/core/stations.py) and the names a chain gives it, as the floor's blocks are
made from a world's vocabulary (rtb/core/blocks.py), and the station's chains composed (`expand`).

    house@dining_arm: find:green_tin, pickup:green_tin, place:green_tin>tray, place:red_block>tray

- `find:<thing>`: find a thing that lies where the camera does not see it from the arm's rest pose (one of the
  station's `unseen` places), and keep it in view: `in_view` within `FIND_M` of the lens, with a second's grace for
  a glance away, held `HOLD_S`;
- `pickup:<thing>`: pick a thing up and hold it, as the floor's Pickup's check is: `held`, held `HOLD_S`;
- `place:<thing>>tray`: put a thing in the station's tray and let go of it: the thing inside the tray's region, lying
  on its plate whichever way up (`_lying`), at rest and untouched by the robot, held `HOLD_S`. A thing the hand does
  not hold is picked up first, by the agent as by the reference.
Each block's reference is the station's (rtb/core/references/station.py), and its limit `BY_STATION` from that
reference's time.

A station's chain (`expand`) has the station's robot at its mount, facing the way it is bolted; every thing of the
station on the surface, each named one where its tasks can be done (a Find's at the unseen places alone, the rest at
any place), and no person. What the hand holds goes from task to task (rtb/core/hand.py): a Pickup takes an empty
hand; a Place leaves it empty, from empty (a pick and a put) or holding its own thing; a Find leaves it as it was.

A Find is a chain's first task, or it is none: an unseen place is out of sight from the arm's rest pose alone. Once
the arm has moved, its camera may look at the next Find's thing already. With one thing found at `left` from the
reference's own view of it and the other at `far_left`, a second Find given then was done in its hold's 2 s, with the
arm never moved, in all four worlds, for one of the two orders of their two things (placement seed 0, 30 November
2026; 4 of the 48 pairs of places and orders there are, the solver's own views aside).

`expand` refuses, naming the case and the task: a block that is not a station's; a thing the station does not have; a
Find after the first task, or of a thing the case itself puts where the rest pose may see it; a Pickup or a Place
while the hand holds another thing (put that one in the tray first); a Pickup of the thing in the hand; a task that
names a thing an earlier Place put in the tray.
"""

from __future__ import annotations

import copy
import math

from . import hand
from .blocks import Block, Draft, _held, _names
from .case import ObjectSpec
from .hand import Use
from .shortform import Asked, assembled, changed, derived, given_spots, is_block, solver
from .stations import TRAY_PLATE_M, Station, StationThing, heading

FIND_M = 0.5  # how far from the lens a Find's thing is seen: the arm reaches about as far
BY_STATION = {"times": 3, "floor_s": 60, "round_s": 10}  # an arm's moves at a table: a minute at least
OPTIONS = {"camera": {"hz": 5}}  # a station's robot's options in a chain: its camera at 5 pictures a second
TRAY = "tray"  # a Place's second name: the station's tray
LYING_M = 0.005  # a Place's band of heights reaches this far past the thing's own half sizes


def _thing(station: Station, name: str, block: str) -> StationThing:
    if name not in station.things:
        raise ValueError(f"no thing {name!r} at the station; its things: {', '.join(station.things)} (a {block} "
                         f"names one)")
    return station.things[name]


def _spots(name: str, station: Station, at, unseen: bool) -> tuple[str, ...]:
    """The spots a thing may lie at for a block: the station's places (its unseen ones for a Find), or of those the
    ones `at` lists."""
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


def find(name: str, station: Station, names: tuple[str, ...], at=None) -> Draft:
    """`find:<thing>`: find a thing lying out of the camera's sight at the arm's rest pose, and keep it in view."""
    (key,) = _names("find", names, ":<thing>")
    thing = _thing(station, key, "find")
    check = {"in_view": {"entity": key, "max_m": FIND_M, "grace_s": 1}}
    return Draft({"say": f"Find {thing.say} on {station.say} and keep it in your camera's view.", "category": "find",
                  "needs_sight": True, "success": _held(check), "reference": {"kind": "station", "find": key},
                  "limit_s": 90}, things=(key,), at=_spots(name, station, at, unseen=True))


def pickup(name: str, station: Station, names: tuple[str, ...], at=None) -> Draft:
    """`pickup:<thing>`: pick a thing up and hold it."""
    (key,) = _names("pickup", names, ":<thing>")
    thing = _thing(station, key, "pickup")
    return Draft({"say": f"Pick up {thing.say}.", "category": "pickup", "needs_sight": True,
                  "success": _held({"held": {"by": "robot", "entity": key}}),
                  "reference": {"kind": "station", "pickup": key}, "limit_s": 120},
                 things=(key,), at=_spots(name, station, at, unseen=False))


def place(name: str, station: Station, names: tuple[str, ...], at=None) -> Draft:
    """`place:<thing>>tray`: put a thing in the station's tray and let go of it. The thing is moved: no later task may
    name it."""
    key, target = _names("place", names, ":<thing>><place>")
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
                  "limit_s": 150}, things=(key,), moved=(key,), at=_spots(name, station, at, unseen=False))


def _lying(station: Station, key: str, thing: StationThing) -> list[float]:
    """The heights of the thing's centre lying on the tray's plate whichever way up: from its smallest half size over
    the plate to its largest, `LYING_M` more each way."""
    halves = [v / 2 for v in ObjectSpec.model_validate({"name": key, "at": "x", **thing.object}).extent()]
    top = float(station.surface) + TRAY_PLATE_M
    return [round(top + min(halves) - LYING_M, 4), round(top + max(halves) + LYING_M, 4)]


# A station's blocks: a Find, a Pickup and a Place of each of its things.
STATION_BLOCKS: dict[str, Block] = {
    "find": Block(find, lambda name, station: [(t,) for t in station.things], BY_STATION),
    "pickup": Block(pickup, lambda name, station: [(t,) for t in station.things], BY_STATION, Use.TAKES),
    "place": Block(place, lambda name, station: [(t, TRAY) for t in station.things], BY_STATION, Use.PUTS),
}


# ---------------------------------------------------------------------------------------------- the composer
def expand(data: dict, world, label: str, name: str, station: Station) -> dict:
    """A station's short form (its solver spawns at the station `name`) as the mapping `Case.model_validate` takes:
    each task from its block, the station's things where its tasks can be done, the robot facing the way it is bolted
    (the module's text). `label` names the case in a refusal."""
    from .abilities import STATION

    robot, given = solver(data), given_spots(data)[0]
    yaw = robot.get("yaw", heading(station))
    if not isinstance(yaw, (int, float)) or not abs(math.remainder(yaw - heading(station), math.tau)) <= 1e-3:
        raise ValueError(f"{label}: its robot's `yaw` is {yaw!r}, and the arm at {name} is bolted facing "
                         f"{station.yaw:g} degrees: leave its `yaw` out")
    bolted = {**robot, "yaw": heading(station)}
    robots = {"robot": bolted} if "robot" in data else {"robots": [bolted if r is robot else r for r in data["robots"]]}
    holds: hand.Hand = hand.Empty()
    placed: dict[str, str] = {}
    places: dict[str, tuple[str, ...]] = {}  # each named thing's spots, those every task that names it allows
    tasks, forms = [], []
    for i, task in enumerate(data["tasks"], 1):
        if not is_block(task):
            raise ValueError(f"{label}: task {i}: a station's case names its tasks by their blocks, and this one is "
                             f"written out")
        asked = Asked.of(label, i, task, STATION, f"the arm at {name} is bolted to {station.say}")
        block = STATION_BLOCKS[asked.block]
        try:
            draft = block.make(name, station, asked.names, at=asked.at)
            (key,) = draft.things
            if key in placed:
                raise ValueError(f"{key} was put in the tray by {placed[key]}, and no later task may name a thing an "
                                 f"earlier one moved: leave this task out, or put it before that one")
            if asked.block == "find":
                _out_of_sight(i, key, given.get(key, []), station.unseen_spots(name))
            holds = hand.after(holds, block.hand, key, f"put it in the tray first (place:{{held}}>{TRAY})"
                               + (", or leave this task out" if holds == hand.Holding(key) else ""))
            if key in given and asked.at is not None:
                raise ValueError(f"`at` gives {key}'s places a second time: the case's own `objects` gave them")
            places[key] = tuple(s for s in places.get(key, draft.at) if s in draft.at)
            if not places[key]:
                raise ValueError(f"none of {key}'s places is left: this task asks {', '.join(draft.at)}, and the tasks "
                                 f"before it others")
            tasks.append(changed(draft.task, asked.changes))
        except ValueError as e:
            raise ValueError(f"{asked.label}: {e}") from None
        forms.append(None if "limit_from_reference" in data else dict(block.limit_from))
        placed |= dict.fromkeys(draft.moved, asked.said)
    objects = list(data.get("objects") or [])
    for key, thing in station.things.items():
        if key not in given:
            spots = places.get(key, tuple(station.place_spots(name)))
            objects.append({"name": key, **copy.deepcopy(thing.object), "at": list(spots)})
    out = {**derived(data, limit_from_reference=BY_STATION), **robots, "objects": objects}
    return assembled(out, tasks, forms, f"{label}: task 1")


def _out_of_sight(i: int, key: str, given: list[str], unseen: list[str]) -> None:
    """Refuse a Find the arm's camera may have done already when it is given (the module's text): one after the first
    task, or of a thing the case itself puts elsewhere than at the unseen places."""
    if i > 1:
        raise ValueError(f"its goal may already hold when it is given: the arm has moved, and its camera may look at "
                         f"{key} from where the task before it ended; a station's Find is its chain's first task alone: "
                         f"put it first, or leave it out")
    seen = [s for s in given if s not in unseen]
    if seen:
        raise ValueError(f"its goal may already hold when it is given: the case's own `objects` put {key} at "
                         f"{', '.join(seen)}, where the arm's camera may see it from the start; a Find's thing lies at one "
                         f"of {', '.join(unseen)}")
