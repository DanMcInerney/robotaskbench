"""The scripted references, one class per `reference.kind` of a case, and each kind's check of its own `reference`
block.

The references derive from `Agent` (rtb/core/agents.py), whose `Reference` picks one of these by kind. `KINDS` is the
one table of them: each kind's class, the check of which names its block uses that the world or the case lacks (a
case's `check_names` asks it), and whether it drives any robot by its entity. `kind` reads a case's, and refuses one
that is none of these as the case loads.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .arm import FetchReference, unknown_fetch_names
from .coverage import CoverageReference, unknown_coverage_names
from .crossing import CrossingReference, unknown_crossing_names
from .custom import PythonReference, unknown_python_names
from .hunt import HuntReference, unknown_hunt_names
from .inspect import InspectReference, unknown_inspect_names
from .knife import KnifeReference, unknown_knife_names
from .pellet_hunt import PelletHuntReference, unknown_pellet_hunt_names
from .push import PushReference, unknown_push_names
from .route import DockReference, RouteReference, StopsReference, unknown_names, unknown_stop_names
from .station import StationReference, unknown_station_names
from .track import TrackReference, unknown_track_names

if TYPE_CHECKING:
    from ..agents import Agent
    from ..case import Case
    from ..world import WorldMap


@dataclass(frozen=True)
class Kind:
    """One `reference.kind`: the class that plays it, the check of its block (the names it uses that the world or the
    case lacks), and whether it drives any robot by its entity (a side of a match, a scripted robot) or a lone solver,
    `robot`, alone. A hunt (a duel's house), a pellet hunt (cv-hunt's) and a knife hunt (hv-knife's) drive a side only."""

    plays: type[Agent]
    unknown_names: Callable[[Case, WorldMap], list[str]]
    drives_sides: bool = False


KINDS = {"route": Kind(RouteReference, unknown_names, drives_sides=True),
         "coverage": Kind(CoverageReference, unknown_coverage_names),
         "fetch": Kind(FetchReference, unknown_fetch_names),
         "dock": Kind(DockReference, unknown_names),
         "track": Kind(TrackReference, unknown_track_names),
         "push": Kind(PushReference, unknown_push_names),
         "inspect": Kind(InspectReference, unknown_inspect_names),
         "stops": Kind(StopsReference, unknown_stop_names),
         "hunt": Kind(HuntReference, unknown_hunt_names, drives_sides=True),
         "pellet_hunt": Kind(PelletHuntReference, unknown_pellet_hunt_names, drives_sides=True),
         "knife": Kind(KnifeReference, unknown_knife_names, drives_sides=True),
         "station": Kind(StationReference, unknown_station_names),
         "crossing": Kind(CrossingReference, unknown_crossing_names),
         "python": Kind(PythonReference, unknown_python_names, drives_sides=True)}
SIDE_KINDS = sorted(name for name, k in KINDS.items() if k.drives_sides)


def kind(case: Case) -> Kind:
    """The kind of a case's reference (a route, when its block names none). One that is none of RTB's is refused,
    by name, as the case loads (rtb/core/case.py's `check_names`)."""
    name = case.reference.get("kind", "route")
    if name not in KINDS:
        raise ValueError(f"case {case.id}: its reference is of kind {name!r}, and RTB has no reference of that kind: "
                         f"give one of {sorted(KINDS)}")
    return KINDS[name]
