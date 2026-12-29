"""What tasks and worlds there are: `rtb tasks` and `rtb worlds`."""

from __future__ import annotations

from dataclasses import dataclass
from ..exits import Refused, refusing
from . import pairs, yamlfile
from .case import Case, load_case
from .reference_time import reference_time
from .world import WorldMap


@dataclass(frozen=True)
class Listed:
    """A listed case: each task's sentence, and each robot it is scored on with its shortest and longest reference time
    in seconds (None in a versus case)."""

    id: str
    world: str
    tasks: tuple[str, ...]
    robots: dict[str, tuple[float, float] | None]
    versus: bool


def cases(robots: list[str] | str | None = None, *, tasks: int | str | tuple[int, int] | None = None,
          worlds: list[str] | str | None = None) -> list[Listed]:
    """The listed cases that one of `robots` is scored on, that give this many `tasks` one after another (2, "2-3" or a
    pair), in one of `worlds`. With `tasks` it lists no versus case."""
    robots = [robots] if isinstance(robots, str) else robots or []
    worlds = [worlds] if isinstance(worlds, str) else worlds or []
    with refusing():
        fewest, most = (1, float("inf")) if tasks is None else pairs.tasks_range(tasks)
        rows = pairs.listed()
        everywhere = {path: yamlfile.load(path)["world"] for path, _ in rows}
        for robot in robots:
            _known("robot", robot, dict.fromkeys(r for _, its in rows for r in its))
        for world in worlds:
            _known("world", world, dict.fromkeys(everywhere.values()))
        maps = {name: WorldMap.load(name) for name in set(everywhere.values()) if not worlds or name in worlds}
        found = [(load_case(path, maps[everywhere[path]]), [r for r in its if not robots or r in robots])
                 for path, its in rows if everywhere[path] in maps]
    return [Listed(case.id, case.world, tuple(task.say for task in case.tasks or [case]),
                   {each: _times(case, each) for each in its}, case.match is not None)
            for case, its in found
            if its and (tasks is None or (case.match is None and fewest <= pairs.tasks_in(case) <= most))]


def _known(what: str, asked: str | None, known) -> None:
    if asked is not None and asked not in known:
        choices = list(known)
        raise Refused(f"no case has a {what} {asked!r}; the cases' {what}s are {', '.join(choices)}",
                      code=f"unknown_{what}", choices=choices)


def _times(case: Case, robot: str) -> tuple[float, float] | None:
    case = pairs.case_for(case, robot)
    recorded = [reference_time(case, seed) for seed in case.seeds.dev + case.seeds.test]
    recorded = [t for t in recorded if t is not None]
    return (min(recorded), max(recorded)) if recorded else None


def render(found: list[Listed]) -> str:
    out = []
    for case in found:
        count = "versus" if case.versus else f"{len(case.tasks)} task{'s' if len(case.tasks) > 1 else ''}"
        out.append(f"{case.id}  ({case.world}, {count})")
        out += [f"    {say}" for say in (case.tasks if len(case.tasks) == 1
                                         else (f"{i}. {say}" for i, say in enumerate(case.tasks, 1)))]
        out.append("    " + (", ".join(robot if times is None else f"{robot} {times[0]:.0f}-{times[1]:.0f} s"
                                       for robot, times in case.robots.items()) or "no robot scored yet"))
    if not found:
        out.append("no case is all of that")
    return "\n".join(out)


@dataclass(frozen=True)
class StationListed:
    name: str
    say: str
    robots: tuple[str, ...]
    places: tuple[str, ...]
    things: tuple[str, ...]
    tray: str
    yaw: float

    def said(self) -> dict:
        return {"name": self.name, "say": self.say, "robots": list(self.robots), "places": list(self.places),
                "things": list(self.things), "tray": self.tray, "yaw": self.yaw}


@dataclass(frozen=True)
class World:
    """A world, with what a chain's text can name in it, and every `spot` and `region`, which a case file can. `starts`
    are the spots its robot may start on."""

    name: str
    starts: tuple[str, ...]
    places: tuple[str, ...]
    things: tuple[str, ...]
    areas: tuple[str, ...]
    people: tuple[str, ...]
    spots: tuple[str, ...]
    regions: tuple[str, ...]
    stations: tuple[StationListed, ...]

    def said(self) -> dict:
        return {"world": self.name, "starts": list(self.starts), "places": list(self.places),
                "things": list(self.things), "areas": list(self.areas), "people": list(self.people),
                "spots": list(self.spots), "regions": list(self.regions),
                "stations": {s.name: s.said() for s in self.stations}}


def worlds(names: list[str] | None = None) -> list[World]:
    """The worlds `names` names, or every world whose vocabulary names a task."""
    from .chains import every_world
    from .compose import start_spots, world_named
    from .stations import stations_in
    from .vocabulary import Vocabulary

    with refusing():
        maps = {name: world_named(name) for name in names} if names else every_world()
        out = []
        for name, world in maps.items():
            said = Vocabulary.of(world)
            stations = tuple(
                StationListed(sname, st.say, tuple(st.robots), tuple(sorted(st.places)),
                              tuple(sorted(st.things)), st.tray_region(sname), float(st.yaw))
                for sname, st in sorted(stations_in(world).items())
            )
            out.append(World(name, tuple(start_spots(world)), tuple(sorted(said.places)), tuple(sorted(said.things)),
                             tuple(sorted(said.areas)), tuple(sorted(said.people)), tuple(sorted(world.spots)),
                             tuple(sorted(world.regions)), stations))
    return out


def render_worlds(found: list[World]) -> str:
    out = []
    for world in found:
        out.append(world.name)
        for what in ("starts", "places", "things", "areas", "people", "spots", "regions"):
            if names := getattr(world, what):
                out.append(f"    {what}: {', '.join(names)}")
        if world.stations:
            out.append("    stations:")
            for st in world.stations:
                out.append(f"      {st.name} ({st.say}; robots: {', '.join(st.robots)}; "
                           f"things: {', '.join(st.things)}; tray: {st.tray})")
    return "\n".join(out)
