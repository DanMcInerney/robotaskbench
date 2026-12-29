"""What each robot can do, and where: one table, for the composer, the chain sampler and `rtb robots`.

A robot with a base works on the floor. One without is bolted to a station (rtb/core/stations.py), and does the
station's blocks. The verdicts:
- `proven`: its reference passes the world's tier-1 case of the block on every seed. Chains are drawn of these alone;
- `unproven`: it can attempt the block, and no tier-1 case lists it;
- `cannot`: the block needs what it lacks, or is not its setting's;
- `nothing`: the world names nothing the block could take.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

from .blocks import BLOCKS, Block, nameable
from .station_blocks import STATION_BLOCKS
from .vocabulary import Vocabulary

FLOOR, STATION = "floor", "station"
SETTINGS: dict[str, dict[str, Block]] = {FLOOR: BLOCKS, STATION: STATION_BLOCKS}
SAID = {FLOOR: "on the floor", STATION: "at a station"}
Verdict = Literal["proven", "unproven", "cannot", "nothing"]


@dataclass(frozen=True)
class Ability:
    """The verdict, and the cases that prove it, or why not."""

    verdict: Verdict
    why: str


@dataclass(frozen=True)
class Fair:
    """What a chain can be drawn of in one world for some robots of one setting: each spot it may start at, with the
    blocks every robot is proven to do from there and their namings."""

    setting: str
    starts: dict[str, dict[str, list[tuple[str, ...]]]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return any(self.starts.values())


def setting_of(robot: str) -> str:
    from .categories import declared, has

    return FLOOR if has(declared(robot), "base") else STATION


def refusal(case, robot: str) -> list[str]:
    """Why `robot` cannot attempt the case for where it is: on the floor, or at whose station."""
    from .stations import station_of
    from .world import WorldMap

    found = station_of(case, WorldMap.load(case.world))
    mine = setting_of(robot)
    if found is None:
        return [] if mine == FLOOR else [f"{robot} works at a station, bolted down (its body has no base), and the "
                                         f"case is on the floor (rtb/core/abilities.py)"]
    name, station = found
    from pathlib import Path

    if robot not in station.robots and not any(
        r.startswith("./") and (Path(case.world).parent / r).resolve() == Path(robot) for r in station.robots
    ):
        return [f"the case is at station {name}, on {station.say}, where {' or '.join(station.robots)} is bolted, not "
                f"{robot} (rtb/core/abilities.py)"]
    if mine == FLOOR:
        return [f"{robot} has a mobile base and cannot be bolted to station {name} on {station.say}"]
    return []


def namings(world, robot: str) -> dict[str, list[tuple[str, ...]]]:
    """Each block of the robot's setting, with its every naming in the world."""
    from .stations import stations_in

    if setting_of(robot) == FLOOR:
        return nameable(BLOCKS, Vocabulary.of(world), world)
    out: dict[str, list[tuple[str, ...]]] = {}
    for name, station in stations_in(world).items():
        if robot in station.robots:
            for block, named in nameable(STATION_BLOCKS, name, station).items():
                have = out.setdefault(block, [])
                have += [n for n in named if n not in have]
    return out


def ability(name: str, world, robot: str, block: str, sealed: bool = False) -> Ability:
    """The verdict for `robot` and `block` in the world `name`. `sealed`: on its product's own link."""
    from ..kits.wire import has_wire
    from .categories import RULES, can_attempt, own_capabilities
    from .pairs import proving

    setting = setting_of(robot)
    if block not in SETTINGS[setting]:
        other = next(s for s, blocks in SETTINGS.items() if block in blocks)
        return Ability("cannot", f"{block} is done {SAID[other]}, and {robot} works {SAID[setting]}")
    if sealed and not has_wire(robot):
        return Ability("cannot", f"{robot} has no wire, so it cannot run sealed (rtb/kits/wire.py)")
    caps = own_capabilities(robot)
    if not can_attempt(block, caps):
        needs = " or ".join(" + ".join(sorted(s)) for s in RULES[block])
        return Ability("cannot", f"{block} needs {needs}; {robot} has {', '.join(sorted(caps)) or 'none of them'}")
    if not namings(world, robot).get(block):
        where = "for it to name" if setting == FLOOR else f"for it at a station of {robot}'s"
        return Ability("nothing", f"world {name} has nothing {where}")
    cases = proving(name, block, robot)
    if cases:
        return Ability("proven", ", ".join(cases))
    return Ability("unproven", f"no tier-1 case of {block} in {name} lists {robot} (cases/shipped.yaml)")


def table(worlds: Sequence[str] | None = None, robots: Sequence[str] | None = None, sealed: bool = False
          ) -> dict[str, dict[str, dict[str, Ability]]]:
    """Each world's table, each robot's verdict for every block; by default every world and robot."""
    from .chains import every_world
    from .compose import world_named

    maps = {w: world_named(w) for w in worlds} if worlds else every_world()
    robots = list(robots or every_robot())
    blocks = all_blocks()
    return {w: {r: {b: ability(w, world, r, b, sealed) for b in blocks} for r in robots} for w, world in maps.items()}


def every_robot() -> tuple[str, ...]:
    """The installed kits, and the robot packages that ship with suites."""
    from ..robots import DARK, KITS
    from .root import REPO

    bundled = sorted(p.parent.name for p in (REPO / "suites").glob("*/robots/*/traits.yaml"))
    return tuple(dict.fromkeys((*KITS, *DARK, *bundled)))


def all_blocks() -> tuple[str, ...]:
    return tuple(dict.fromkeys(b for blocks in SETTINGS.values() for b in blocks))


def fair(name: str, world, robots: Sequence[str], blocks: Sequence[str] | None = None) -> Fair:
    """What chains can be drawn of in the world for every robot of `robots`, which must share a setting."""
    from .compose import start_spots
    from .pairs import proven
    from .stations import stations_in

    settings = {setting_of(r) for r in robots}
    if len(settings) != 1:
        raise ValueError(f"{' and '.join(robots)} work in different settings ("
                         f"{'; '.join(f'{r} {SAID[setting_of(r)]}' for r in robots)}), and a chain is in one")
    (setting,) = settings

    def proven_here(named: dict[str, list[tuple[str, ...]]]) -> dict[str, list[tuple[str, ...]]]:
        return {block: n for block, n in named.items() if block in SETTINGS[setting]
                and (blocks is None or block in blocks) and set(robots) <= set(proven(name, block))}

    if setting == FLOOR:
        here = proven_here(nameable(BLOCKS, Vocabulary.of(world), world))
        return Fair(FLOOR, {spot: here for spot in start_spots(world)})
    return Fair(STATION, {spot: proven_here(nameable(STATION_BLOCKS, spot, station))
                          for spot, station in stations_in(world).items() if set(robots) <= set(station.robots)})


def render(tables: dict[str, dict[str, dict[str, Ability]]], why: bool = False) -> str:
    """The tables as text, a robot a line and a block a column; `why` adds what each verdict rests on."""
    marks = {"proven": "yes", "unproven": "untried", "cannot": "no", "nothing": "-"}
    blocks = all_blocks()
    width = max(len(m) for m in marks.values())
    rows = []
    for w, by_robot in tables.items():
        name_w = max([len(w), *(len(r) + 2 for r in by_robot)])
        rows.append((f"{w:<{name_w}}  " + "  ".join(f"{b:<{max(width, len(b))}}" for b in blocks)).rstrip())
        for r, by_block in by_robot.items():
            cells = [f"{marks[by_block[b].verdict]:<{max(width, len(b))}}" for b in blocks]
            rows.append(f"  {r:<{name_w - 2}}  " + "  ".join(cells) + f"  {SAID[setting_of(r)]}")
            if why:
                rows += [f"      {b}: {marks[a.verdict]}: {a.why}" for b, a in by_block.items()]
        rows.append("")
    return "\n".join(rows + LEGEND)


LEGEND = ["yes: proven, its reference passes the world's tier-1 case of the block, and chains are drawn of these",
          "untried: it can attempt the block, and no tier-1 case lists it (cases/shipped.yaml says why, where it does)",
          "no: it cannot: the block needs what it lacks, or is done where it does not work (`--why` says which)",
          "-: the world names nothing the block could take"]
