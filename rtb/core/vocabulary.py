"""What a task can name in a world: the `vocabulary:` of its map file. A key is the entity's or the region's own name,
which the checks use too.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..exits import labelled


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Drop(_Strict):
    """Where and how a carried thing is put down at a place."""

    region: str
    via: str  # the spot it is approached from
    face: float  # degrees: the way the robot heads to the region


class Place(_Strict):
    """A place that a sentence can name: a Go's goal, a Push's or a Carry's target."""

    say: str  # with its article: "the study", "the cafe's door"
    region: str | None = None  # that the robot must be inside; the entry's key unless given
    spot: str | None = None  # where a reference goes; the entry's key unless given
    drop: Drop | None = None  # none: it takes no Carry


class Pick(_Strict):
    """How an arm approaches a thing at one of its places: from which spot, and heading which way."""

    via: str
    face: float  # degrees


class Thing(_Strict):
    """A loose thing that a sentence can name. What can be done with it is what it gives: a Find needs `near_m` and
    `approach_m`, a Push `push`, a Pickup or a Carry a pick at one of its places."""

    say: str  # "the red ball"
    object: dict[str, Any] | None = None  # an ObjectSpec's fields but `name` and `at`
    mover: dict[str, Any] | None = None  # or a MoverSpec's but `name` and `start`, of kind object
    # the spots the seed may put it at, as a list, or each with its pick (None: it can't be picked up there)
    at: list[str] | dict[str, Pick | None]
    near_m: float | None = Field(None, gt=0)  # how near is next to it
    approach_m: float | None = Field(None, gt=0)  # where a Find's reference stops, from its centre
    goal_z: float | None = None  # a flyer's height on the last leg of a Find
    push: bool = False  # a base can shove it along the floor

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
    say: str  # "the whole kitchen floor"
    region: str | None = None  # the entry's key unless given
    via: str  # the spot that a sweep starts from
    lane_m: float = Field(0.25, gt=0)
    reference: dict[str, Any] = {}  # its coverage block's keys that differ from the block's


class Person(_Strict):
    """Someone a Follow names, who waits for the robot and then walks."""

    say: str  # the Follow's whole sentence
    mover: dict[str, Any]  # a MoverSpec's fields but `name`
    check: dict[str, Any] = {}  # the `follows` leaf's keys that differ from the block's
    reference: dict[str, Any]  # the track block but `kind` and `target`


class Character(_Strict):
    """A person or pet of the world's. It takes the first of its haunts that is clear of a chain's ways: one spot to
    stand at, or several to wander between."""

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
    cruise_z: float | None = None  # a flyer's height (m) in the references
    places: dict[str, Place] = {}
    things: dict[str, Thing] = {}
    areas: dict[str, Area] = {}
    people: dict[str, Person] = {}
    cast: dict[str, Character] = {}

    @classmethod
    def of(cls, world) -> "Vocabulary":
        """The world's vocabulary; empty where it gives none, and then no task can be named there."""
        with labelled(f"world {world.name}: vocabulary"):
            vocabulary = cls.model_validate(world.extra.get("vocabulary") or {})
        missing = vocabulary.unknown_names(world)
        if missing:
            raise ValueError(f"world {world.name}: vocabulary names unknown {', '.join(missing)}")
        return vocabulary

    def unknown_names(self, world) -> list[str]:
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
            if isinstance(offset, dict):  # one for each spot
                spots += list(offset)
        for key, a in self.areas.items():
            regions.append(a.region or key)
            spots.append(a.via)
        for p in self.people.values():  # where they wait and walk, and where a reference goes
            stops = [p.mover.get("start"), p.reference.get("goal"), *(stop for _, stop in p.mover.get("schedule") or [])]
            spots += [s for stop in stops if stop is not None for s in ([stop] if isinstance(stop, str) else stop)]
        for c in self.cast.values():
            spots += [s for h in c.haunts for s in h]
        return sorted({f"spot {s}" for s in spots if s not in world.spots}
                      | {f"region {r}" for r in regions if r not in world.regions})

    def place(self, name: str, world) -> tuple[str, str, str]:
        """A place's name in a sentence, its region, and the spot a reference goes to."""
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
