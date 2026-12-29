"""A sampler of fair chains, so that a solver can be tried on cases nobody has tuned it to.

    rtb tasks --draw N [--world WORLD ...] [--robot ROBOT ...] [--seed S] [--tasks 1-4] [--blocks go,find,...]

A block is drawn for a robot only in a world where its reference has done it on every seed (rtb/core/abilities.py), and
a chain is kept only if it composes and every robot can attempt all of it. `rtb dev gates` shows whether the reference
does it.

Each world draws from its own stream, by the seed and its name, whichever other worlds are asked for. They are dealt in
turn, so the first `n` of a larger sample are the sample of `n`. Each choice is even: how many tasks, the start, the
heading, then for each task a block, and one of its namings.
"""

from __future__ import annotations

import itertools
import random
from typing import Sequence

from .abilities import FLOOR, Fair, all_blocks, fair as fair_for
from .blocks import BLOCKS, nameable
from .compose import CHAIN_ROBOT, chain_id, world_named, world_names
from .pairs import tasks_range
from .shortform import task_text
from .vocabulary import Vocabulary
from .world import WorldMap, world_key

TASKS = (1, 4)  # the fewest and the most in a chain
HEADINGS = (-135, -90, -45, 0, 45, 90, 135, 180)  # degrees
TRIES = 12  # of one task, before the chain is begun again
STALE = 500  # chains begun in a row with none new: the world has given all it has


def sample(count: int, *, seed: int = 0, worlds: Sequence[str] | None = None, robots: Sequence[str] | None = None,
           tasks: int | str | tuple[int, int] = TASKS, blocks: Sequence[str] | None = None,
           sealed: bool = False) -> list[str]:
    """`count` chains' texts, fair for every one of `robots`. `worlds` are all in which the robots have a fair block,
    unless given. `sealed`: as each robot attempts it on its product's own link."""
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
        raise ValueError(f"no world has a block {' and '.join(robots)} is known to do: the shipped manifest "
                         f"(cases/shipped.yaml) lists none of their tier-1 cases with them all")
    shares = [count // len(named) + (i < count % len(named)) for i in range(len(named))]
    drawn = [_draws(name, maps[name], fair[name], share, seed, robots, (lo, hi), blocks, sealed)
             for name, share in zip(named, shares)]
    return [text for row in itertools.zip_longest(*drawn) for text in row if text is not None]


def every_world() -> dict[str, WorldMap]:
    """Every world whose vocabulary names a task, with its map."""
    maps = {name: world_named(name) for name in world_names()}
    return {name: world for name, world in maps.items() if nameable(BLOCKS, Vocabulary.of(world), world)}


def _draws(name: str, world, fair: Fair, count: int, seed: int, robots: list[str], tasks: tuple[int, int],
           blocks: Sequence[str] | None, sealed: bool) -> list[str]:
    if count == 0:
        return []
    from .case import load_case
    from .pairs import attempt

    who = " and ".join(robots)
    starts = [spot for spot, here in fair.starts.items() if here]
    if not fair:
        raise ValueError(f"world {name}: no block{' of ' + ', '.join(blocks) if blocks else ''} that "
                         f"{who} is known to do there: the shipped manifest (cases/shipped.yaml) "
                         f"lists none of its tier-1 cases with {'them all' if len(robots) > 1 else 'it'}")
    rng = random.Random(f"{seed}/{name}")
    kept: dict[str, str] = {}
    stale = 0
    while len(kept) < count:
        if stale >= STALE:
            raise ValueError(f"world {name}: {len(kept)} distinct chains of {tasks[0]} to {tasks[1]} tasks fair for "
                             f"{who}, not {count}: the last {STALE} begun gave none new (ask fewer, "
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
