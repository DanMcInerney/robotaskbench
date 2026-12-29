"""The scripted references, one class per `reference.kind` of a case, and each kind's check of its own block."""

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
    """The class that plays a `reference.kind`, the check of its block's names, and whether it drives any robot by its
    entity (a side of a match) or only a lone solver."""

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
         "knife": Kind(KnifeReference, unknown_knife_names, drives_sides=True),
         "station": Kind(StationReference, unknown_station_names),
         "crossing": Kind(CrossingReference, unknown_crossing_names),
         "python": Kind(PythonReference, unknown_python_names, drives_sides=True)}
SIDE_KINDS = sorted(name for name, k in KINDS.items() if k.drives_sides)


def kind(case: Case) -> Kind:
    name = case.reference.get("kind", "route")
    if name not in KINDS:
        raise ValueError(f"case {case.id}: its reference is of kind {name!r}, and RTB has no reference of that kind: "
                         f"give one of {sorted(KINDS)}")
    return KINDS[name]
