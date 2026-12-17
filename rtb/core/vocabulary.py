"""The world's vocabulary: what a task can name in a world.

A world's map file (worlds/<name>.yaml) may give a top-level `vocabulary:` section, which the map keeps as it is
(`WorldMap.extra`). It says what a sentence can name there, each thing once: the places a Go goes to, the loose things
a Find looks for and a Pickup lifts, the floors a Cover goes over, the people a Follow names, and the cast of standing
people and pets. The blocks (rtb/core/blocks.py) make a task from a name by it, and the scene rule (rtb/core/scene.py)
places its things and its cast. A key is the entity's or the region's own name, so a block's check names what the case
files name: the house's ball is `red_toy`.

`Vocabulary.of(world)` is the one reader: it validates the section and refuses a spot or a region the map lacks.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Drop(_Strict):
    """Where a carried thing is put down at a place, and the put's approach (a fetch step's `place`, `via`, `face`)."""

    region: str
    via: str
    face: float  # degrees: the way the robot heads to the region


class Place(_Strict):
    """A place a sentence can name: a Go's goal, a Push's or a Carry's target."""

    say: str  # as a sentence names it, with its article: "the study", "meeting room B", "the cafe's door"
    region: str | None = None  # the region the robot must be inside; default: the entry's key
    spot: str | None = None  # where a reference goes; default: the entry's key
    drop: Drop | None = None  # where and how a thing carried here is put down; a place with none takes no Carry


class Pick(_Strict):
    """How an arm approaches a thing lying at one of its places (a fetch step's `via` and `face`)."""

    via: str
    face: float  # degrees


class Thing(_Strict):
    """A loose thing a sentence can name: what a Find looks for, a Pickup lifts, a Push or a Carry moves. Its key is its
    entity's name in checks (`red_toy`, `red_box`), so a block's check reads as the case files' do."""

    say: str  # "the red ball"
    object: dict[str, Any] | None = None  # an ObjectSpec's fields but `name` and `at`: a loose object
    mover: dict[str, Any] | None = None  # a MoverSpec's fields but `name` and `start`: the house's ball (kind: object)
    # The spots the seed may put it at. A mapping gives each spot its pick (None: it cannot be picked up there); a list
    # is a mapping with no picks.
    at: list[str] | dict[str, Pick | None]
    # What can be done with it is what it says of itself, each taken from a case file that does it: a Find by `near_m`
    # and `approach_m`, a Push by `push`, a Pickup and a Carry by a pick at a place (`at`). A block refuses a thing
    # that says nothing of it.
    near_m: float | None = Field(None, gt=0)  # Find: how near counts as next to it (`near`'s d)
    approach_m: float | None = Field(None, gt=0)  # Find's reference stops this short of its centre
    goal_z: float | None = None  # a flyer's height on the last leg of a Find to it
    push: bool = False  # a Push may name it: a box a base can shove along the floor

    @model_validator(mode="after")
    def _one_body(self):
        if (self.object is None) == (self.mover is None):
            raise ValueError("a thing is a loose `object` or a `mover` of kind object: give exactly one")
        if not self.at:
            raise ValueError("a thing lies somewhere: give `at`")
        if (self.near_m is None) != (self.approach_m is None) or (self.goal_z is not None and self.near_m is None):
            raise ValueError("a thing a Find can name gives `near_m` and `approach_m`, and `goal_z` with them for a "
                             "flyer; one no Find can name gives none of the three")
        return self

    def spots(self) -> list[str]:
        return list(self.at)

    def picks(self) -> dict[str, Pick]:
        return {s: p for s, p in self.at.items() if p is not None} if isinstance(self.at, dict) else {}


class Area(_Strict):
    """A floor a Cover goes over."""

    say: str  # as the sentence's object: "the whole kitchen floor"
    region: str | None = None  # default: the entry's key
    via: str  # the spot a sweep starts from
    lane_m: float = Field(0.25, gt=0)
    reference: dict[str, Any] = {}  # further keys of the coverage block where this area's differ from the block's


class Person(_Strict):
    """Someone a Follow names: they wait for the robot, then walk. Their key is their entity's name."""

    say: str  # the Follow's sentence, whole: worlds describe the person each in its own way
    mover: dict[str, Any]  # a MoverSpec's fields but `name`: start, schedule, speed, waits_for_robot_m, yield_m
    check: dict[str, Any] = {}  # the `follows` leaf's keys where this walk's differ from the block's (min_s)
    reference: dict[str, Any]  # the track block but `kind` and `target`: goal, standoff_m, z, escort


class Character(_Strict):
    """One of the world's standing people or pets. Its key is its entity's name. It takes the first of its haunts that
    is clear of a chain's ways (rtb/core/scene.py): a haunt of one spot is where it stands, of several where it
    wanders."""

    kind: Literal["person", "pet"] = "person"
    speed: float = Field(gt=0)
    dwell_s: tuple[float, float] = (3.0, 8.0)
    yield_m: float | None = None  # None: the mover's default
    haunts: list[list[str]] = Field(min_length=1)

    @model_validator(mode="after")
    def _haunts_name_spots(self):
        if any(not h for h in self.haunts):
            raise ValueError("a haunt names at least one spot")
        return self


class Vocabulary(_Strict):
    cruise_z: float | None = None  # the flyers' cruise height in route, find and dock references (m); None: no `z`
    places: dict[str, Place] = {}
    things: dict[str, Thing] = {}
    areas: dict[str, Area] = {}
    people: dict[str, Person] = {}
    cast: dict[str, Character] = {}

    @classmethod
    def of(cls, world) -> "Vocabulary":
        """The world's vocabulary, validated. A world that gives none has an empty one, in which no task can be
        named. A spot or a region it names that the map lacks is refused."""
        try:
            vocabulary = cls.model_validate(world.extra.get("vocabulary") or {})
        except ValidationError as e:
            raise ValueError(f"world {world.name}: vocabulary: {e}") from None
        missing = vocabulary.unknown_names(world)
        if missing:
            raise ValueError(f"world {world.name}: vocabulary names unknown {', '.join(missing)}")
        return vocabulary

    def unknown_names(self, world) -> list[str]:
        """The spots and regions the vocabulary names that the map lacks."""
        spots, regions = [], []
        for key, p in self.places.items():
            regions.append(p.region or key)
            spots.append(p.spot or key)
            if p.drop:
                regions.append(p.drop.region)
                spots.append(p.drop.via)
        for t in self.things.values():
            spots += t.spots() + [p.via for p in t.picks().values()]
            offset = (t.object or {}).get("offset")
            if isinstance(offset, dict):  # an offset for each spot
                spots += list(offset)
        for key, a in self.areas.items():
            regions.append(a.region or key)
            spots.append(a.via)
        for p in self.people.values():  # where the person waits, where their walk may take them, where a reference goes
            stops = [p.mover.get("start"), p.reference.get("goal"), *(stop for _, stop in p.mover.get("schedule") or [])]
            spots += [s for stop in stops if stop is not None for s in ([stop] if isinstance(stop, str) else stop)]
        for c in self.cast.values():
            spots += [s for h in c.haunts for s in h]
        return sorted({f"spot {s}" for s in spots if s not in world.spots}
                      | {f"region {r}" for r in regions if r not in world.regions})

    def place(self, name: str, world) -> tuple[str, str, str]:
        """A place a task may name, as (how a sentence says it, its region, the spot a reference goes to). Only a
        place with an entry: a region of the map with none may be one the seed moves, or one a check alone names (a
        drop's, the mat's), and nothing says how a sentence would call it."""
        entry = self.places.get(name)
        if entry is None:
            raise ValueError(f"no place {name!r} in world {world.name}; its places: "
                             f"{', '.join(sorted(self.places)) or 'none'} (a place is an entry of `places` in the "
                             f"world's `vocabulary`)")
        return entry.say, entry.region or name, entry.spot or name

    def thing(self, name: str, world) -> Thing:
        if name not in self.things:
            raise ValueError(f"no thing {name!r} in world {world.name}; its things: "
                             f"{', '.join(sorted(self.things)) or 'none'}")
        return self.things[name]
