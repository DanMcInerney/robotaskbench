"""The chain composer: a case whose tasks are named, not written out.

    house@hall/0: go:kitchen, find:red_toy, dock          a chain's text (`parse`)

    chain := world "@" spot [ "/" degrees ] ":" task { "," task }      degrees: counter-clockwise from the map's x
    task  := block [ ":" name [ ">" name ] ]

    tasks: [go:meeting_a, {find: red_box, at: [mb, mc]}, {dock: null, directions: "..."}]      a case file's short form

`expand` makes either into what `Case.model_validate` takes: each task from its block (rtb/core/blocks.py) and the
world's vocabulary, the scene by rtb/core/scene.py, and a station's by rtb/core/station_blocks.py. It refuses a task
whose goal already holds when it is given, or that names a thing an earlier task moved.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from ..exits import Refused, labelled
from . import station_blocks, yamlfile
from .blocks import BLOCKS, Draft, places_of
from .case_id import LETTERS
from .scene import THING_CLEAR_M, cast, lies_at, plan
from .shortform import (NAME, Asked, assembled, changed, derived, given_spots, is_block, is_short, read_task, solver,
                        task_text)
from .stations import station_at
from .vocabulary import Vocabulary
from .world import WORLDS_DIR, WorldMap, world_key

ID_BLOCKS_MAX = 48  # an id is a file's name in places
# A world is a name or a map's path, which may have an `@` in it.
_CHAIN = re.compile(rf"\s*([^\s:]*[^\s:/.@])\s*@\s*({NAME})\s*(?:/\s*([-+]?\d+(?:\.\d+)?)\s*)?:(.*)", re.DOTALL)
CHAIN_ROBOT = {"name": "lekiwi", "options": {"camera": {"hz": 5}}}


def is_chain(arg) -> bool:
    """Whether a case argument is a chain's text: it has an `@` and is no file. So is one begun and not finished."""
    if not isinstance(arg, str) or "@" not in arg or arg.rstrip().endswith((".yaml", ".yml")):
        return False
    try:
        return not Path(arg).is_file()
    except (OSError, ValueError):  # no name a file could have
        return True


def parse(text: str, world_map: WorldMap | None = None) -> dict:
    """A chain's text as the short form's mapping. Names are checked only when it is expanded."""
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
    """The station at `spot`; None also for a world that isn't there, which `expand` refuses by name."""
    try:
        found = station_at(world_map or WorldMap.load(world), spot)
    except OSError:
        return None
    return None if found is None else found[1]


def chain_id(text: str) -> str:
    """A chain's id, `h3-go-find-dock~1a2b3c`, with a hash of what the text says, so that one case has one id however it
    is written. A file's id may have no `~`, so a chain never reads a file's baseline."""
    return _id(*_parts(text))


def _parts(text: str) -> tuple[str, str, float | None, list[str]]:
    """A chain's world, start spot, heading in degrees and tasks."""
    said = _CHAIN.fullmatch(text)
    if said is None:
        raise ValueError(f"chain {text!r} is not `world@spot[/degrees]: task, task`, as "
                         f"`house@hall/0: go:kitchen, dock`; {worlds_there_are()}")
    world, spot, heading, body = said.groups()
    degrees = None if heading is None else math.remainder(float(heading), 360.0)
    degrees = 180.0 if degrees == -180.0 else degrees  # one number for one heading
    tasks = []
    for i, task in enumerate(body.split(","), 1):
        read = read_task(task)
        if read is None:
            raise ValueError(f"chain {text!r}: task {i}, {task.strip()!r}, is not `block`, `block:name` or "
                             f"`block:name>name`")
        tasks.append(task_text(*read))
    return world, spot, degrees, tasks


def _id(world: str, spot: str, degrees: float | None, tasks: list[str]) -> str:
    said = json.dumps([world_key(world), spot, repr(float(degrees or 0.0)), tasks])
    blocks = [task.partition(":")[0] for task in tasks]
    named = len(blocks)
    while len("-".join(blocks[:named])) > ID_BLOCKS_MAX:
        named -= 1
    more = f"-and{len(blocks) - named}" if named < len(blocks) else ""
    letter = LETTERS.get(world_key(world), Path(world).stem[0])  # a label only: the hash says which world it is
    return (f"{letter}{len(tasks)}-{'-'.join(blocks[:named])}{more}"
            f"~{hashlib.sha256(said.encode()).hexdigest()[:6]}")


def world_names() -> list[str]:
    return sorted(p.stem for p in WORLDS_DIR.glob("*.yaml") if "spots" in (yamlfile.load(p) or {}))


def worlds_there_are() -> str:
    return f"the worlds are {', '.join(world_names())}, or the path of a map's file"


def world_named(world: str) -> WorldMap:
    try:
        return WorldMap.load(world)
    except OSError:
        raise Refused(f"no world {world!r}; {worlds_there_are()}", code="unknown_world",
                      choices=world_names()) from None


@dataclass(frozen=True)
class _Entry:
    """A task: one the case writes out, or a block's, made again (`make`) with the places its thing has left."""

    label: str
    draft: Draft
    make: Callable[[object], Draft] | None = None
    limit_from: dict | None = None

    def remade(self, places: dict) -> Draft:
        with labelled(self.label):
            return self.make(places)


def _solver_station(data: dict, world: WorldMap):
    robot = solver(data)
    spawn = None if robot is None else robot.get("spawn")
    return station_at(world, spawn) if isinstance(spawn, str) else None


def _start(data: dict, world: WorldMap, vocabulary: Vocabulary, name: str) -> np.ndarray:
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
    """The spots a robot may start on: where a route can begin."""
    return sorted(s for s, p in world.spots.items() if p[2] == 0.0 and s not in world.walkway_spots and s in world.graph)


def expand(data: dict, world: WorldMap) -> dict:
    """A short form as the mapping `Case.model_validate` takes. One with nothing to expand comes back as it is."""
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

    def made(asked: Asked, holding: bool, at) -> Draft:
        more = {"holding": True} if holding else {}
        draft = BLOCKS[asked.block].draft((vocabulary, world), asked.names, at, **more)
        return replace(draft, task=changed(draft.task, asked.changes))

    entries: list[_Entry] = []
    places: dict[str, dict] = {}  # each thing's, with their picks
    moved: dict[str, str] = {}  # each thing and person that a task leaves elsewhere, by which
    done: dict[str, str] = {}
    held: str | None = None  # what the hand holds
    for i, task in enumerate(data["tasks"], 1):
        if not is_block(task):
            entries.append(_Entry(f"{name}: task {i}", Draft(task)))
            continue
        asked = Asked.of(name, i, task, FLOOR, "the robot starts on the floor")
        block = BLOCKS[asked.block]
        holding = block.hand == "puts" and held is not None and asked.names[:1] == (held,)
        with labelled(asked.label):
            for n in asked.names:
                if n in moved and not (holding and n == held):
                    raise ValueError(f"{n} was moved by {moved[n]}, and no later task may name a thing or a person an "
                                     f"earlier one moved: leave this task out, or put it before that one")
            draft = made(asked, holding, asked.at)
            if (thing := draft.thing) is not None:
                if asked.at is not None and (thing in given or thing in places):
                    raise ValueError(f"`at` gives {thing}'s places a second time: the case's own "
                                     f"{'objects or movers' if thing in given else 'earlier task'} gave them")
                if thing not in places:
                    places[thing] = places_of(vocabulary.thing(thing, world), given.get(thing, asked.at), world)
                draft = made(asked, holding, places[thing])
            if draft.does in done:
                raise ValueError(f"it is done already when it is given: {done[draft.does]} {draft.does}: leave this "
                                 f"task out")
            held = block.leaves_in_hand(held, thing, f"put {held} down first (`place:{held}><place>`), leave this "
                                                     f"task out, or put it before the Pickup")
        entries.append(_Entry(asked.label, draft, partial(made, asked, holding),
                              None if "limit_from_reference" in data else block.limit_from))
        if draft.moves:
            moved[draft.thing or draft.person] = asked.said
        if draft.does is not None:
            done[draft.does] = asked.said
    own = {m["name"]: m for m in data.get("movers") or [] if isinstance(m, dict) and "name" in m}
    walkers = {p: own.get(p) or {"name": p, **vocabulary.people[p].mover}
               for e in entries if (p := e.draft.person) is not None}
    bodies = {o["name"]: o for o in data.get("objects") or [] if isinstance(o, dict) and "name" in o}
    offsets = {t: (bodies[t] if t in bodies else vocabulary.things[t].object or {}).get("offset") for t in places}

    def planned(things: dict[str, list[str]], fixed: set[str]):
        return plan(world, start, [(e.label, e.draft.task) for e in entries], things, fixed=fixed, people=walkers,
                    offsets=offsets)

    def with_left(e: _Entry) -> Draft:
        return e.remade({s: places[e.draft.thing][s] for s in left[e.draft.thing]})

    # the places that the scene rule leaves each thing, and that every task which names it can use
    left = planned({t: list(p) for t, p in places.items()}, set(given)).places
    for thing in places:
        naming = [e for e in entries if e.draft.thing == thing]
        if not left[thing]:
            raise ValueError(f"{naming[0].label}: none of {thing}'s places is left: {', '.join(places[thing])} each "
                             f"lie within {THING_CLEAR_M:g} m of where the robot starts or of an earlier task's way")
        for e in naming:
            left[thing] = [s for s in left[thing] if s in with_left(e).at]

    def drop(e: _Entry, thing: str, spots: list[str], why: str) -> None:
        """Take from a thing the places at which a task would be done as it is given."""
        if thing in given:
            raise ValueError(f"{e.label}: its goal already holds when it is given: {why}, where the case's own "
                             f"`objects` or `movers` put it")
        left[thing] = [s for s in left[thing] if s not in spots]
        if not left[thing]:
            raise ValueError(f"{e.label}: its goal already holds when it is given: {why}, at every place it has left "
                             f"({', '.join(spots)}): name another goal, or give {thing} other places with `at`")

    for e in entries:  # a thing that already lies where a Push is to bring it
        if (region := e.draft.thing_in) is not None:
            thing = e.draft.thing
            inside = [s for s in left[thing] if _within(world, region, lies_at(world, s, offsets[thing]))]
            if inside:
                drop(e, thing, inside, f"{thing} lies in {region}")
    # A robot that already stands where a Go or a Dock is to bring it. If the task before ends there beside its thing,
    # the thing loses those places, which changes the ways.
    while True:
        ways = planned(left, set(left))
        again = False
        for i, e in enumerate(entries):
            if (region := e.draft.robot_in) is None:
                continue
            ends = ways.ends[i - 1] if i else [(start, None)]
            inside = [place for end, place in ends if _within(world, region, end)]
            if not inside:
                continue
            thing = entries[i - 1].draft.thing if i else None
            if None in inside or thing is None:
                raise ValueError(f"{e.label}: its goal already holds when it is given: the robot "
                                 f"{'may end the task before it' if i else 'starts'} in {region}")
            drop(e, thing, sorted(set(inside), key=left[thing].index),
                 f"the task before it ends beside {thing}, in {region}")
            again = True
        if not again:
            break
    tasks = [(e.draft if e.draft.thing is None else with_left(e)).task for e in entries]

    out = derived(data)
    briefs = [task.get("brief") or {} for task in tasks]
    told = (*(task.get("say", "") for task in tasks), *(b.get(k, "") for b in briefs for k in ("text", "directions")))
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
            if isinstance(body.get("offset"), dict):  # one per spot left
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
    return assembled(out, tasks, [e.limit_from for e in entries], entries[0].label)


def _within(world: WorldMap, region: str, p) -> bool:
    """Whether a point is inside a region and not on its edge, where a way into the next room ends."""
    box = world.region(region)
    p = np.asarray(p, dtype=float)[:2]
    return bool(np.all(p > box.lo()[:2] + 1e-6) and np.all(p < box.hi()[:2] - 1e-6))
