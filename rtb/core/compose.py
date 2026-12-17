"""The chain composer: a case of several tasks named, not written out.

A case can be given in a short form, which names each task by its block and leaves out what follows from the names:

    house@hall/0: go:kitchen, find:red_toy, dock          a chain's text (`parse`)

    id: o3-go-find-dock                                   a case file's short form
    world: office
    robot: {name: lekiwi, spawn: op_e, yaw: 3.1416, options: {camera: {hz: 5, width: 640, height: 480}}}
    tasks:
      - go:meeting_a
      - {find: red_box, at: [mb, mc, lobby, k_w]}         a block with what this case changes of it
      - {dock: null, directions: "Your mat is ..."}

`expand` makes of either the mapping `Case.model_validate` takes (rtb/core/case.py), so nothing after `load_case`
knows the difference. Each task comes from its block (rtb/core/blocks.py) and the world's vocabulary
(rtb/core/vocabulary.py), and the scene from the scene rule (rtb/core/scene.py).

Chain text:

    chain := world "@" spot [ "/" degrees ] ":" task { "," task }
    task  := block [ ":" name [ ">" name ] ]

Spaces around the marks are ignored. `degrees` is the robot's heading at the start, counter-clockwise from the map's x
axis, 0 when not given. A chain's robot is `CHAIN_ROBOT` until another is swapped in, as for any case. A chain whose
spot is a station's (rtb/core/stations.py) is that station's: its robot is the one bolted there, facing the way it is
bolted, and it gives no heading; its tasks are the station's blocks, composed by rtb/core/station_blocks.py (`expand`
hands it every short form whose solver spawns at a station). Which robot works where, and does which blocks, is
rtb/core/abilities.py's.

In a short form:
- a task is a full `Task` mapping (it has `category`), a block as text (`go:kitchen`), or a mapping of one block to its
  names (`{find: red_box}`, `{dock: null}`) with what the case changes of it (`OVERRIDES`): `say`; `directions` and
  `text`, the brief's; `limit_s`; `hold_s`; `at`, the places of the block's thing; `reference`, keys laid over the
  block's;
- a list of one task is a case of one task, with its fields at the top;
- what the case leaves out is derived: `engine` and `seeds` (`DERIVED`), `limit_from_reference` (each block's own
  form: the case's is that of a block that goes a way, and a task of another block carries its own), each task's
  `limit_s` (the block's), `movers` (the cast, and the person a Follow names), the things its tasks name, and `safety.watch`
  (the people) when a thing is a mover, since nearing it is the task and no near miss. What it gives is taken as given: its `movers` are the people
  in place of the cast, and a thing it gives by name in `objects` or `movers` lies where it says.

`expand` refuses, naming the case and the task: a block, a place, a thing, an area or a person it does not know; a
task that names a thing or a person an earlier task moved (a Pickup, a Push, a Carry, a Follow); a Pickup or a Carry
once a Pickup has filled the robot's hand (rtb/core/hand.py), as at a station; a task whose check
already holds when it is given (a Go or a Dock to where the robot may stand, a Push of a thing that lies in its goal),
or that an earlier task has done (a second Find of a thing, a second Cover of a floor, wherever in the chain); a thing
none of whose places is left by the scene rule; a Pickup of a thing with no pick at any place left; a Follow of a
person the robot would have set off or driven into before it is given, and a way past where a Push or a Carry left its
thing (rtb/core/scene.py). Where the task before a Go or a Dock ends beside its thing, the thing loses the places
that would end it in the goal, and the task is refused only when none is left.

A chain's text has an id made for it (`chain_id`), which no case file's can be: `load_case` refuses a file whose id
has a `~`, so a chain never reads another case's baseline.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import hand, station_blocks, yamlfile
from .blocks import BLOCKS, Draft, places_of
from .case_id import LETTERS
from .scene import THING_CLEAR_M, Refused, cast, lies_at, plan
from .shortform import (NAME, Asked, assembled, changed, derived, given_spots, is_block, is_short, read_task, solver,
                        task_text)
from .stations import station_at
from .vocabulary import Vocabulary
from .world import WORLDS_DIR, WorldMap, world_key

ID_BLOCKS_MAX = 48  # how many characters of an id name its blocks, at most: an id is a file's name in places
CHAIN_ROBOT = {"name": "lekiwi", "options": {"camera": {"hz": 5}}}


def is_chain(arg) -> bool:
    """Whether a case argument is a chain's text and not the path of a file: text with an `@` that is no file there
    is, and does not end as a YAML file's name does. Text that is a chain begun and not finished (`house@hall`) is
    one, so that `parse` says what is wrong with it. A `Path` is never a chain."""
    if not isinstance(arg, str) or "@" not in arg or arg.rstrip().endswith((".yaml", ".yml")):
        return False
    try:
        return not Path(arg).is_file()
    except (OSError, ValueError):  # no name a file could have: too long, or with a character no path takes
        return True


def parse(text: str, world_map: WorldMap | None = None) -> dict:
    """A chain's text as the short form's mapping, with the id made for it. A ValueError says what is wrong and
    where; the names are checked against the world when the mapping is expanded. At a station, the robot is the
    station's, facing the way it is bolted, and a heading is refused. `world_map`: the map of the world the text
    names, where the caller has it already."""
    world, spot, degrees, tasks = _parts(text)
    found = _station(world, spot, world_map)
    if found is None:
        robot = {**copy.deepcopy(CHAIN_ROBOT), "spawn": spot, "yaw": math.radians(degrees or 0.0)}
    elif degrees is not None:
        raise ValueError(f"chain {text!r}: {spot} is a station, where {found.robots[0]} is bolted facing {found.yaw:g} "
                         f"degrees: leave the heading out (`{Path(world).stem}@{spot}: ...`)")
    else:
        robot = {"name": found.robots[0], "options": copy.deepcopy(station_blocks.OPTIONS), "spawn": spot,
                 "yaw": math.radians(found.yaw)}
    return {"id": _id(world, spot, degrees, tasks), "world": world, "robot": robot, "tasks": tasks}


def _station(world: str, spot: str, world_map: WorldMap | None = None):
    """The station at `spot` of the world a chain names (whose map is `world_map`, where given), or None: for a spot
    that is no station's, and for a world that is not there, which `expand` refuses by name."""
    try:
        found = station_at(world_map or WorldMap.load(world), spot)
    except OSError:
        return None
    return None if found is None else found[1]


def chain_id(text: str) -> str:
    """A chain's id: its world's letter (`case_id.LETTERS`), how many tasks, its blocks, and after `~` six hex digits
    of the SHA-256 of what the text says, `h3-go-find-dock~1a2b3c`. The hash is of the parsed values and not of the
    text, so one case has one id however it is written (spaces; `/0`, `/-0`, `/360` and no heading; `house` and
    `worlds/house.yaml`), and two cases have two (`/90` and `/90.0000001`). The blocks are named up to
    `ID_BLOCKS_MAX` characters, and past that counted, so an id fits a file's name however long the chain."""
    return _id(*_parts(text))


def _parts(text: str) -> tuple[str, str, float | None, list[str]]:
    """A chain's world, start spot, heading in degrees (over -180, up to 180; None when it gives none) and tasks,
    each task as canonical text. The start is between the first `:` and the last `@` before it, so a world's path may
    have an `@` in it."""
    form = "a chain is `world@spot[/degrees]: task, task`, as `house@hall/0: go:kitchen, dock`"
    if not isinstance(text, str) or "@" not in text:
        raise ValueError(f"chain {text!r}: no `@` between its world and its start spot; {form}")
    head, colon, body = text.partition(":")
    if "@" not in head:
        raise ValueError(f"chain {text!r}: no `@` between its world and its start spot before its first `:`; {form}")
    world, _, start = head.rpartition("@")
    if not colon:
        raise ValueError(f"chain {text!r}: no `:` after its start, {start.strip()!r}; {form}")
    spot, slash, heading = (part.strip() for part in start.partition("/"))
    world = world.strip()
    if not Path(world).stem or re.search(r"\s", world):
        raise ValueError(f"chain {text!r}: its world, {world!r}, is not one name; {worlds_there_are()}; {form}")
    if not re.fullmatch(NAME, spot):
        raise ValueError(f"chain {text!r}: its start spot, {spot!r}, is not a spot's name; {form}")
    degrees: float | None = None
    if slash:
        try:
            degrees = float(heading)
        except ValueError:
            degrees = math.nan
        if not math.isfinite(degrees):
            raise ValueError(f"chain {text!r}: its heading, {heading!r}, is not a number of degrees; {form}")
        degrees = degrees % 360.0  # one heading, one number: 360 and -0 are 0, 270 is -90
        degrees = 0.0 if degrees >= 360.0 else degrees - 360.0 if degrees > 180.0 else degrees
    tasks = []
    for i, task in enumerate(body.split(","), 1):
        said = read_task(task)
        if said is None:
            raise ValueError(f"chain {text!r}: task {i}, {task.strip()!r}, is not `block`, `block:name` or "
                             f"`block:name>name`")
        tasks.append(task_text(*said))
    return world, spot, degrees, tasks


def _id(world: str, spot: str, degrees: float | None, tasks: list[str]) -> str:
    said = json.dumps([world_key(world), spot, repr(float(degrees or 0.0)), tasks])  # no heading is a heading of 0
    blocks = [task.partition(":")[0] for task in tasks]
    named = len(blocks)
    while len("-".join(blocks[:named])) > ID_BLOCKS_MAX:
        named -= 1
    more = f"-and{len(blocks) - named}" if named < len(blocks) else ""
    letter = LETTERS.get(world_key(world), Path(world).stem[0])  # only a label: the hash says which world it is
    return (f"{letter}{len(tasks)}-{'-'.join(blocks[:named])}{more}"
            f"~{hashlib.sha256(said.encode()).hexdigest()[:6]}")


def world_names() -> list[str]:
    """Every world map name in `worlds/` that defines spots."""
    return sorted(p.stem for p in WORLDS_DIR.glob("*.yaml") if "spots" in (yamlfile.load(p) or {}))


def worlds_there_are() -> str:
    """The worlds a case can name, for a refusal's message."""
    return f"the worlds are {', '.join(world_names())}, or the path of a map's file"


def world_named(world: str) -> WorldMap:
    """The world a short form names; a ValueError names the worlds there are when it is none of them."""
    try:
        return WorldMap.load(world)
    except OSError:
        raise ValueError(f"no world {world!r}; {worlds_there_are()}") from None


@dataclass(frozen=True)
class _Written:
    """A task of a short form written out, which is kept as it is."""

    label: str
    task: dict


@dataclass(frozen=True)
class _Block:
    """A task of a short form made from a block (`asked`), with the block's draft: drafted with every place its thing
    may lie at, and made again once the scene rule has left the thing its places."""

    asked: Asked
    task: dict
    draft: Draft
    holding: bool = False

    @property
    def label(self) -> str:
        return self.asked.label


_Entry = _Written | _Block  # one task of a short form on its way to a `Task` mapping


def _solver_station(data: dict, world: WorldMap):
    """The station the short form's solver spawns at, as (its name, the `Station`), or None."""
    robot = solver(data)
    spawn = None if robot is None else robot.get("spawn")
    return station_at(world, spawn) if isinstance(spawn, str) else None


def _start(data: dict, world: WorldMap, vocabulary: Vocabulary, name: str) -> np.ndarray:
    """Where the case's solver starts: a floor spot of the map's graph, where a route can begin."""
    robot = solver(data)
    spawn = None if robot is None else robot.get("spawn")
    starts = start_spots(world)
    if spawn not in starts:
        place = vocabulary.places.get(spawn) if isinstance(spawn, str) else None
        hint = "" if place is None else f" ({spawn} is a place, and its spot is {place.spot or spawn})"
        raise ValueError(f"{name}: its robot's `spawn`, {spawn!r}, names no spot of world {world.name} a robot can "
                         f"start at{hint}; the spots are {', '.join(starts)}")
    return world.spot(robot["spawn"])[:2] + np.asarray(robot.get("offset", (0.0, 0.0)), dtype=float)


def start_spots(world: WorldMap) -> list[str]:
    """The spots a short form's robot may start on: the floor spots of the map's graph, where a route can begin."""
    return sorted(s for s, p in world.spots.items() if p[2] == 0.0 and s not in world.walkway_spots and s in world.graph)


def expand(data: dict, world: WorldMap) -> dict:
    """A short form as the mapping `Case.model_validate` takes: each block made into its task, and the scene the case
    leaves out derived. A mapping with nothing to expand comes back as it is."""
    if not is_short(data):
        return data
    name = f"case {data.get('id')}"
    station = _solver_station(data, world)
    if station is not None:
        return station_blocks.expand(data, world, name, *station)
    from .abilities import FLOOR

    vocabulary = Vocabulary.of(world)
    start = _start(data, world, vocabulary, name)
    given, given_movers = given_spots(data)

    def made(asked: Asked, at, holding: bool = False) -> tuple[Draft, dict]:
        if asked.block == "place":
            draft = BLOCKS[asked.block].make(vocabulary, world, asked.names, at=at, holding=holding)
        else:
            draft = BLOCKS[asked.block].make(vocabulary, world, asked.names, at=at)
        return draft, changed(draft.task, asked.changes)

    # each task from its block, its thing at every place it may lie at
    entries: list[_Entry] = []
    places: dict[str, dict] = {}  # each thing's places to choose from, with their picks
    moved: dict[str, str] = {}
    found: dict[str, str] = {}
    covered: dict[str, str] = {}
    holds: hand.Hand = hand.Empty()
    for i, task in enumerate(data["tasks"], 1):
        if not is_block(task):
            entries.append(_Written(f"{name}: task {i}", task))
            continue
        asked = Asked.of(name, i, task, FLOOR, "the robot starts on the floor")
        holding_it = (asked.block == "place" and isinstance(holds, hand.Holding)
                      and bool(asked.names) and asked.names[0] == holds.thing)
        try:
            for n in asked.names:
                if n in moved and not (holding_it and n == holds.thing):
                    raise ValueError(f"{n} was moved by {moved[n]}, and no later task may name a thing or a person an "
                                     f"earlier one moved: leave this task out, or put it before that one")
            draft, said = made(asked, asked.at, holding=holding_it)
            for thing in draft.things:
                if asked.at is not None and (thing in given or thing in places):
                    raise ValueError(f"`at` gives {thing}'s places a second time: the case's own "
                                     f"{'objects or movers' if thing in given else 'earlier task'} gave them")
                if thing not in places:
                    places[thing] = places_of(vocabulary.thing(thing, world), given.get(thing, asked.at), world)
                draft, said = made(asked, places[thing], holding=holding_it)
            for thing in draft.found:
                if thing in found:
                    raise ValueError(f"its goal already holds or is known when it is given: {found[thing]} found "
                                     f"{thing}, which lies where it lay: leave this task out")
            if draft.covered in covered:
                raise ValueError(f"it is done already when it is given: {covered[draft.covered]} covered "
                                 f"{draft.covered}: leave this task out")
            holds = hand.after(holds, BLOCKS[asked.block].hand, next(iter(draft.things), None),
                               "put {held} down first (`place:{held}><place>`), leave this task out, or put it before "
                               "the Pickup")
        except ValueError as e:
            raise ValueError(f"{asked.label}: {e}") from None
        entries.append(_Block(asked, said, draft, holding=holding_it))
        moved |= dict.fromkeys(draft.moved, asked.said)
        found |= dict.fromkeys(draft.found, asked.said)
        if draft.covered is not None:
            covered[draft.covered] = asked.said
    # each person a task follows: the case's own mover of that name, or the vocabulary's
    own = {m["name"]: m for m in data.get("movers") or [] if isinstance(m, dict) and "name" in m}
    walkers = {p: own.get(p) or {"name": p, **vocabulary.people[p].mover}
               for e in entries if isinstance(e, _Block) for p in e.draft.people}
    # where each thing lies by its spot: the offset of the case's own object of that name, or of the vocabulary's
    bodies = {o["name"]: o for o in data.get("objects") or [] if isinstance(o, dict) and "name" in o}
    offsets = {t: (bodies[t] if t in bodies else vocabulary.things[t].object or {}).get("offset") for t in places}

    def planned(things: dict[str, list[str]], fixed: set[str]):
        try:
            return plan(world, start, [e.task for e in entries], things, fixed=fixed, people=walkers, offsets=offsets)
        except Refused as e:
            raise ValueError(f"{entries[e.task].label}: {e}") from None
        except ValueError as e:
            raise ValueError(f"{name}: {e}") from None

    def remade(e: _Block, thing: str) -> tuple[Draft, dict]:
        try:
            return made(e.asked, {s: places[thing][s] for s in left[thing]}, holding=e.holding)
        except ValueError as e2:
            raise ValueError(f"{e.label}: {e2}") from None

    # the places the scene rule leaves each thing, and of those the ones every task that names it can be done at
    first = planned({t: list(p) for t, p in places.items()}, set(given))
    left: dict[str, list[str]] = {}
    for thing in places:
        naming = [e for e in entries if isinstance(e, _Block) and thing in e.draft.things]
        left[thing] = first.places[thing]
        if not left[thing]:
            raise ValueError(f"{naming[0].label}: none of {thing}'s places is left: {', '.join(places[thing])} each "
                             f"lie within {THING_CLEAR_M:g} m of where the robot starts or of an earlier task's way")
        for e in naming:
            left[thing] = [s for s in left[thing] if s in remade(e, thing)[0].at]

    def drop(e: _Entry, thing: str, spots: list[str], why: str) -> None:
        """Take from a thing the places at which a task's check would hold when it is given."""
        if thing in given:
            raise ValueError(f"{e.label}: its goal already holds when it is given: {why}, where the case's own "
                             f"`objects` or `movers` put it")
        left[thing] = [s for s in left[thing] if s not in spots]
        if not left[thing]:
            raise ValueError(f"{e.label}: its goal already holds when it is given: {why}, at every place it has left "
                             f"({', '.join(spots)}): name another goal, or give {thing} other places with `at`")

    # A task whose check holds when it is given is no task. A thing that lies in the region a Push is to bring it to:
    for e in entries:
        region = e.draft.thing_in if isinstance(e, _Block) else None
        for thing in e.draft.things if region is not None else ():
            inside = [s for s in left[thing] if _within(world, region, lies_at(world, s, offsets[thing]))]
            if inside:
                drop(e, thing, inside, f"{thing} lies in {region}")
    # and a robot that stands in the region a Go or a Dock is to bring it to. The ways are laid with every thing
    # where it is left; where the task before ends beside its thing, the thing loses the places that end it there.
    while True:
        ways = planned(left, set(left))
        again = False
        for i, e in enumerate(entries):
            region = e.draft.robot_in if isinstance(e, _Block) else None
            if region is None:
                continue
            ends = ways.ends[i - 1] if i else [(start, None)]
            inside = [place for end, place in ends if _within(world, region, end)]
            if not inside:
                continue
            before = entries[i - 1] if i else None
            if None in inside or not isinstance(before, _Block) or not before.draft.things:
                raise ValueError(f"{e.label}: its goal already holds when it is given: the robot "
                                 f"{'may end the task before it' if i else 'starts'} in {region}")
            (thing,) = before.draft.things
            drop(e, thing, sorted(set(inside), key=left[thing].index),
                 f"the task before it ends beside {thing}, in {region}")
            again = True
        if not again:
            break
    for i, e in enumerate(entries):
        for thing in e.draft.things if isinstance(e, _Block) else ():
            draft, said = remade(e, thing)
            entries[i] = replace(e, task=said, draft=draft)

    out = derived(data)
    told = tuple(text for e in entries
                 for text in (e.task.get("say", ""), *((e.task.get("brief") or {}).get(k, "") for k in ("text", "directions"))))
    movers = list(data["movers"]) if "movers" in data else cast(vocabulary, world, ways, told)
    movers = [walker for p, walker in walkers.items() if p not in own] + movers
    people = [m["name"] for m in movers if isinstance(m, dict) and m.get("name") not in places]
    objects = list(data.get("objects") or [])
    watched = bool(given_movers & set(places))
    for thing, spots in left.items():
        if thing in given:
            continue
        entry = vocabulary.things[thing]
        if entry.object is not None:
            body = dict(entry.object)
            if isinstance(body.get("offset"), dict):  # an offset for each spot: for each spot left
                body["offset"] = {s: body["offset"][s] for s in spots}
            objects.append({"name": thing, **body, "at": spots})
        else:
            movers.append({"name": thing, **entry.mover, "start": spots})
            watched = True
    if movers or "movers" in data:
        out["movers"] = movers
    if objects or "objects" in data:
        out["objects"] = objects
    safety = data.get("safety") or {}
    if watched and isinstance(safety, dict) and "watch" not in safety:
        out["safety"] = {**safety, "watch": people}

    # each block's own limit form, unless the case gives one for all its tasks
    forms = [None if isinstance(e, _Written) or "limit_from_reference" in data
             else dict(BLOCKS[e.asked.block].limit_from) for e in entries]
    return assembled(out, [e.task for e in entries], forms, entries[0].label)


def _within(world: WorldMap, region: str, p) -> bool:
    """Whether a point is inside a region and not on its edge: a way that enters a room ends on the edge of the room
    beside it, which is not in it."""
    box = world.region(region)
    p = np.asarray(p, dtype=float)[:2]
    return bool(np.all(p > box.lo()[:2] + 1e-6) and np.all(p < box.hi()[:2] - 1e-6))
