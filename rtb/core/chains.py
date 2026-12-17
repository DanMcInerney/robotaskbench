"""Chains by the thousand: a sampler of fair chains from each world's vocabulary.

    rtb tasks --draw N [--world WORLD ...] [--robot ROBOT ...] [--seed S] [--tasks 1-4] [--blocks go,find,...]

    from rtb.core.chains import sample
    sample(20, seed=7, worlds=["house"], robots=["lekiwi"])   # 20 chains' texts, each a case's name

A shipped case is one trial, and a solver can be tuned to it. A chain drawn here is a trial nobody has seen before it
is drawn, made of the same blocks and words in the same worlds, its limits from the map (rtb/core/estimate.py), so a
benchmark of drawn chains is as large as the machines can run. Each text goes wherever a case's name does (a bench file's
`case:`, `rtb dev play`, `rtb dev gates`), and a bench file's `chains:` draws its own (rtb/bench/bench.py).

**Fair: each task one the robot is known to do there, in a chain the map allows.**
- A block is drawn for a robot in a world only where the robot's reference has done it there, every seed: where the
  world's tier-1 case of the block lists the robot in the shipped manifest (`pairs.proven`): the `proven` verdicts of
  the table of what each robot can do (rtb/core/abilities.py, `fair`). So LeKiwi is drawn no Follow (it tops out at
  0.25 m/s against a walker at 0.45: cases/shipped.yaml says so beside h1-follow), the Pupper v3 chains in the house
  alone, of Go, Find and Dock, and an arm bolted to a station (the reBot B601-DM) only its station's Find, Pickup and
  Place, at its station; robots of the floor and of a station are never drawn one chain.
- A chain is kept when the composer takes it (`compose.expand`: no task is done when it is given, no thing lies on an
  earlier way, nobody is walked into, nothing is named after a task moved it), and every robot can attempt every task
  of it as the chain gives it, sealed or not (`pairs.attempt`).
- That the reference does the chain as a whole, and doing nothing does not, is what the gates show
  (`rtb dev gates "<chain>"`); nothing here runs them.

**How it draws.** Each world from a stream of its own, seeded by the seed and the world's name, so a chain is the same
on every machine, whichever other worlds are asked for with it and however the world is written (`house` and
`worlds/house.yaml` are one world, `world.world_key`, and its chains' texts name it `house`):
1. how many tasks, evenly over `tasks`; the start spot, evenly over the world's (`compose.start_spots`); the heading,
   evenly over `HEADINGS`. A station's chain starts at a station of the robot's, with no heading (the arm faces the
   way it is bolted);
2. each task in turn: a block, evenly over the fair ones, then evenly one of the block's namings in the world's
   vocabulary (`blocks.nameable`). It is kept when the chain so far composes, and drawn again otherwise, up to `TRIES`
   times, after which the chain is begun again from step 1 (how many tasks, the start and the heading drawn anew);
3. a chain drawn before (by its id, `compose.chain_id`) is not kept twice.
The worlds' chains are dealt in turn, the first world's first, then the next world's first, and so on: the first `n`
chains of a larger sample are the sample of `n`. Unless worlds are asked for, they are every world in which each robot
has a fair block. A world that gives no new chain in `STALE` begun in a row, before it has given its share, is refused
by name, with how many it gave.
"""

from __future__ import annotations

import itertools
import random
from typing import Sequence

from .abilities import FLOOR, Fair, all_blocks, fair as fair_for
from .blocks import BLOCKS, nameable
from .compose import CHAIN_ROBOT, chain_id, world_named
from .pairs import tasks_range
from .shortform import task_text
from .vocabulary import Vocabulary
from .world import world_key

TASKS = (1, 4)  # how many tasks a chain has, the fewest and the most, unless asked otherwise
HEADINGS = (-135, -90, -45, 0, 45, 90, 135, 180)  # a chain's heading at its start, in degrees
TRIES = 12  # draws of one task of a chain before the chain is begun again
STALE = 500  # chains begun in a row that give no new one, after which a world has given all it has


def sample(count: int, *, seed: int = 0, worlds: Sequence[str] | None = None, robots: Sequence[str] | None = None,
           tasks: int | str | tuple[int, int] = TASKS, blocks: Sequence[str] | None = None,
           sealed: bool = False) -> list[str]:
    """`count` chains' texts, drawn as the module's text says: in `worlds`, each of `tasks` tasks (the fewest and the
    most, as `pairs.tasks_range` reads them), of `blocks` (all unless given), fair for every robot of `robots` (the
    chain's own, LeKiwi, unless given; `sealed`: as each attempts it on its product's own link). The same arguments give
    the same chains in the same order. A ValueError says what is wrong with the arguments, or which world gave too few."""
    from .categories import robots as known

    robots = list(dict.fromkeys(robots or [CHAIN_ROBOT["name"]]))
    lo, hi = tasks_range(tasks)
    if count < 1:
        raise ValueError(f"a sample is of 1 chain or more, not {count}")
    unknown = [f"block {b}" for b in sorted(set(blocks or ()) - set(all_blocks()))]
    unknown += [f"robot {r}" for r in robots if r not in known()]
    if unknown:
        raise ValueError(f"no {', '.join(unknown)}; the blocks are {', '.join(all_blocks())}, the robots "
                         f"{', '.join(known())}")
    maps = {world_key(name): world_named(name) for name in worlds} if worlds else every_world()
    if worlds and len(maps) != len(worlds):
        raise ValueError(f"a world is asked for twice: {', '.join(worlds)}")
    fair = {name: fair_for(name, world, robots, blocks) for name, world in maps.items()}
    named = list(maps) if worlds else [name for name in maps if fair[name]]
    if not named:
        raise ValueError(f"no world has a block {_who(robots)} is known to do: the shipped manifest "
                         f"(cases/shipped.yaml) lists none of their tier-1 cases with them all")
    shares = [count // len(named) + (i < count % len(named)) for i in range(len(named))]
    drawn = [_draws(name, maps[name], fair[name], share, seed, robots, (lo, hi), blocks, sealed)
             for name, share in zip(named, shares)]
    return [text for row in itertools.zip_longest(*drawn) for text in row if text is not None]


def _who(robots: list[str]) -> str:
    return " and ".join(robots)


def every_world() -> dict:
    """Every world whose vocabulary names a task, by its name, with its map."""
    from . import yamlfile
    from .world import WORLDS_DIR

    out = {}
    for path in sorted(WORLDS_DIR.glob("*.yaml")):
        if "spots" in (yamlfile.load(path) or {}):
            world = world_named(path.stem)
            if nameable(BLOCKS, Vocabulary.of(world), world):
                out[path.stem] = world
    return out


def _draws(name: str, world, fair: Fair, count: int, seed: int, robots: list[str], tasks: tuple[int, int],
           blocks: Sequence[str] | None, sealed: bool) -> list[str]:
    """One world's `count` chains, of its fair blocks at each start (`abilities.fair`)."""
    if count == 0:
        return []
    from .case import load_case
    from .pairs import attempt

    starts = [spot for spot, here in fair.starts.items() if here]
    if not fair:
        raise ValueError(f"world {name}: no block{' of ' + ', '.join(blocks) if blocks else ''} that "
                         f"{_who(robots)} is known to do there: the shipped manifest (cases/shipped.yaml) "
                         f"lists none of its tier-1 cases with {'them all' if len(robots) > 1 else 'it'}")
    rng = random.Random(f"{seed}/{name}")
    kept: dict[str, str] = {}
    stale = 0
    while len(kept) < count:
        if stale >= STALE:
            raise ValueError(f"world {name}: {len(kept)} distinct chains of {tasks[0]} to {tasks[1]} tasks fair for "
                             f"{_who(robots)}, not {count}: the last {STALE} begun gave none new (ask fewer, "
                             f"or more tasks or blocks)")
        stale += 1
        start = rng.choice(starts)
        here = fair.starts[start]
        head = f"{name}@{start}/{rng.choice(HEADINGS)}: " if fair.setting == FLOOR else f"{name}@{start}: "
        said: list[str] = []
        for _ in range(rng.randint(*tasks)):
            for _ in range(TRIES):
                block = rng.choice(sorted(here))
                task = task_text(block, rng.choice(here[block]))
                try:
                    case = load_case(head + ", ".join([*said, task]), world)
                except ValueError:
                    continue
                said.append(task)
                break
            else:
                break
        else:
            text = head + ", ".join(said)
            if chain_id(text) not in kept and not any(attempt(case, r, sealed=sealed) for r in robots):
                kept[chain_id(text)] = text
                stale = 0
    return list(kept.values())
