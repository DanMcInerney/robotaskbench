"""What each robot can do, and where: one table, which the composer, the chain sampler and `rtb robots` read.

A robot works in one of two settings, by its body (`setting_of`):
- on the floor: a robot with a base (`base.planar` or `base.flight`) starts on a floor spot of the map's graph and
  does the floor's blocks (`blocks.BLOCKS`: Go, Find, Dock, Pickup, Cover, Push, Carry, Follow);
- at a station: a robot with no base is bolted to a station of a world (rtb/core/stations.py), as the reBot B601-DM is
  to the house's dining table, and does a station's blocks: Find, by pointing its camera; Pickup; and Place, into the
  station's tray, once or many times over. Each floor block but Find and Pickup needs a base to get anywhere.
A case is at a station when its solver spawns at one (`stations.station_of`), and on the floor otherwise. A robot
attempts a case of its own setting only, and a station's case only with the station's own robot (`refusal`, which
`pairs.attempt` asks): a wheeled robot does not stand on a table, and an arm is not set down on the floor.

Within its setting, a robot can attempt a block when it has what the block's category needs (`categories.RULES`, a
block's name being its category's): a Follow needs a camera, a Pickup an arm and a gripper. For each world, robot and
block the table says one of (`ability`):
- `proven`: the robot's reference has done the block alone there on every seed: the world's tier-1 case of the block
  in the robot's setting lists the robot in the shipped manifest (`pairs.proven`; a later variant of it proves
  nothing, `pairs.tier_one`). A chain is drawn of these alone (rtb/core/chains.py, by `fair`);
- `unproven`: it can attempt the block there, and no tier-1 case lists it: its reference has not been run there, or
  did not pass (the manifest says why beside the case);
- `cannot`: it cannot attempt the block, and why: the block is not its setting's, it lacks what the block needs, or
  (sealed) it has no wire to run on;
- `nothing`: the world names nothing the block could take (no person to follow; no station of the robot's).

A block added to a setting shows here with nothing else changed: a station's Track (its camera kept on a thing that
moves past it, a 29 November 2026 idea not yet built) would be one more record in `STATION_BLOCKS`, one category in
`RULES` and a tier-1 case.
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
VERDICTS: tuple[Verdict, ...] = ("proven", "unproven", "cannot", "nothing")


@dataclass(frozen=True)
class Ability:
    """One robot and one block in one world: the verdict, and what it rests on (the cases that prove it, or why
    not)."""

    verdict: Verdict
    why: str


@dataclass(frozen=True)
class Fair:
    """What a chain can be drawn of in one world for some robots of one setting: each spot a chain may start at, with
    the blocks every robot is proven to do from there and each block's namings. A floor chain starts at any floor spot
    of the graph, all with the same blocks; a station's chain at the station, with its own things' namings."""

    setting: str
    starts: dict[str, dict[str, list[tuple[str, ...]]]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return any(self.starts.values())


def setting_of(robot: str) -> str:
    """Where the robot works: on the floor when its body declares a base, else at a station."""
    from .categories import declared, has

    return FLOOR if has(declared(robot), "base") else STATION


def blocks_of(robot: str) -> tuple[str, ...]:
    """The blocks of the robot's setting."""
    return tuple(SETTINGS[setting_of(robot)])


def refusal(case, robot: str) -> list[str]:
    """Why `robot` cannot attempt the case for where it is: a robot of the floor's at a station, an arm bolted nowhere
    put on the floor, or another station's robot at a station; empty when it works where the case is."""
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
    """Each block of the robot's setting with its every naming in the world (`blocks.nameable`): the floor's from the
    world's vocabulary, a station's from its things, at every station of the robot's in the world."""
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
    """The verdict for `robot` and `block` in the world `name` (whose map is `world`), and what it rests on (the
    module's text). `sealed`: as the robot runs on its product's own link, where a camera counts only if the link
    carries it."""
    from ..kits.wire import has_wire
    from .categories import RULES, can_attempt, own_capabilities
    from .pairs import proving

    setting = setting_of(robot)
    if block not in SETTINGS[setting]:
        other = next(s for s, blocks in SETTINGS.items() if block in blocks)
        return Ability("cannot", f"{block} is done {SAID[other]}, and {robot} works {SAID[setting]}")
    if sealed and not has_wire(robot):
        return Ability("cannot", f"{robot} has no wire, so it cannot run sealed (rtb/kits/wire.py)")
    caps = own_capabilities(robot, sealed)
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
    """Each world's table: each robot's verdict for every block (`ability`). The worlds whose map names a task unless
    given; every installed kit or bundled robot package unless given."""
    from .chains import every_world
    from .compose import world_named

    maps = {w: world_named(w) for w in worlds} if worlds else every_world()
    robots = list(robots or every_robot())
    blocks = all_blocks()
    return {w: {r: {b: ability(w, world, r, b, sealed) for b in blocks} for r in robots} for w, world in maps.items()}


def every_robot() -> tuple[str, ...]:
    """Show installed kits and the trait packages shipped with suites."""
    from ..kits import DARK, KITS
    from .root import REPO

    bundled = sorted(p.parent.name for p in (REPO / "suites").glob("*/robots/*/traits.yaml"))
    return tuple(dict.fromkeys((*KITS, *DARK, *bundled)))


def all_blocks() -> tuple[str, ...]:
    """Every block of every setting, each once, the floor's first."""
    return tuple(dict.fromkeys(b for blocks in SETTINGS.values() for b in blocks))


def fair(name: str, world, robots: Sequence[str], blocks: Sequence[str] | None = None) -> Fair:
    """What chains can be drawn of in the world for every robot of `robots`, all of one setting: the blocks (of
    `blocks`, all unless given) each robot is proven to do there (`ability`), with their namings, at each start a
    chain of that setting may have (`Fair`). A ValueError when the robots are not all of one setting: no chain is
    both on the floor and at a station."""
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
    """The tables as text: a world a block of lines, a robot a line, a block a column (`yes` proven, `untried`
    unproven, `no` cannot, `-` nothing), and with `why` what each verdict rests on, under its robot."""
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
