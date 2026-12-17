"""The crossing reference: a route across the ways of people who do not look where they go (o1-go-b).

A mover with no yield distance (`yield_m: 0`) does not see a robot, and walks through one that stands on its line. The
route reference looks only along its own way, so it meets someone who comes from the side, and it stops at each
waypoint, where such a line may cross. This one knows where the lines are, and goes over each when its person will be
away from it the longest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .route import Leg, RouteReference, unknown_names


def unknown_crossing_names(case, world) -> list[str]:
    """What a `crossing` block names that the case or the world lacks: a route's names, and each crossing's spot and
    mover."""
    movers, crossings = {m.name for m in case.movers}, case.reference.get("crossings", {})
    return (unknown_names(case, world) + [f"reference crossing spot {s}" for s in crossings if s not in world.spots]
            + [f"reference crossing mover {m}" for m in crossings.values() if m not in movers])


@dataclass(frozen=True, eq=False)
class Line:
    """Where the mover `who` crosses the robot's way: at `at`, the way going along `way` (a unit vector)."""

    who: str
    at: np.ndarray
    way: np.ndarray


@dataclass(frozen=True)
class Short:
    """Short of the next line (`CrossingReference`). `on_way`: its person was on the robot's way at the last tick."""

    on_way: bool = False


@dataclass(frozen=True)
class Over:
    """Going over the next line (`CrossingReference`): nothing holds the robot until it is past it."""


class CrossingReference(RouteReference):
    """Walks a route to `reference.goal` as the route reference does, across the lines of the people in
    `reference.crossings` (by the spot of the way each crosses at).

    It drives to `wait_m` short of each line (centre to centre), a waypoint of its own, so a fast body slows down into
    it. There it waits until the line's person steps off its way, and goes over then, without a stop. That is when
    they will be away the longest: all the way to their room, their stand in it, and back. Someone who stands in their
    room may set off at any moment, so it never goes then, however clear the way is. A person is on its way while
    nearer its line than the two radii: the robot, still `wait_m` off, needs no more room to set off, and a slow one
    needs the time. It is over once it is the two radii and `clear_m` past theirs.

    A crossing's spot is no waypoint (a route stops at each, here on the line), so the way must run straight through
    it. The route's own holds are for the other movers, and none is made while it goes over. A wait is capped at
    `hold_max_s`, as a route's holds at a waypoint are, each line's on its own: give it more than the longest time
    between two crossings.

    Each line in turn is `Short`, until its person steps off the way with the robot waiting there, then `Over`, until
    the robot is past it and the next is `Short`: `phase` has no mover or table, since its two moves are each made in
    one place (`_blocked`), which a table would only restate.

    Case block: reference: {kind: crossing, crossings: {<spot>: <mover>}, wait_m: 1.1, goal: <spot>, and a route's own
                            keys}
    """

    STRAIGHT_M = 0.05  # the way runs straight through a crossing's spot when it passes this near it
    THERE_M = 0.1  # it is at its wait this near it

    def reset(self, case, world, obs):
        ref = case.reference
        if ref.get("kind") != "crossing":
            raise ValueError(f"CrossingReference cannot run reference kind {ref.get('kind')!r}")
        super().reset(case.model_copy(update={"reference": {**ref, "kind": "route"}}), world, obs)
        crossings = {spot: world.spot(spot)[:2] for spot in ref["crossings"]}
        self.wait_m = float(ref.get("wait_m", 1.1))
        self.movers = [m for m in self.movers if m not in ref["crossings"].values()]
        route = [p for p in self.path if not any(np.allclose(p[:2], at) for at in crossings.values())]
        self.path, self.lines, a = [], [], np.asarray(obs["pose"][:2], dtype=float)
        for p in route:
            length = float(np.linalg.norm(p[:2] - a))
            way = (p[:2] - a) / max(length, 1e-9)
            on_leg = sorted((float((at - a) @ way), spot) for spot, at in crossings.items()
                            if 0.0 < (at - a) @ way < length
                            and abs(way[0] * (at - a)[1] - way[1] * (at - a)[0]) <= self.STRAIGHT_M)
            for along, spot in on_leg:
                line = Line(ref["crossings"][spot], crossings.pop(spot), way)
                self.lines.append(line)
                if along > self.wait_m:
                    self.path.append(np.array([*(line.at - self.wait_m * way), 0.0]))
            self.path.append(p)
            a = p[:2]
        if crossings:
            raise ValueError(f"the way to {self.goal} does not run straight through {', '.join(crossings)}")
        self.phase: Short | Over = Short()

    def _blocked(self, truth) -> bool:
        if truth is None or not self.lines:
            return super()._blocked(truth)
        line = self.lines[0]
        radii = truth.radius.get(self.entity, 0.0) + truth.radius.get(line.who, 0.0)
        ahead = float((line.at - truth.pos[self.entity][:2]) @ line.way)
        if isinstance(self.phase, Over):
            if ahead > -(radii + self.clear_m):
                return False
            self.lines.pop(0)
            self.phase, self.held_s = Short(), 0.0
            return self._blocked(truth)
        rel = truth.pos[line.who][:2] - line.at
        on_way = abs(float(line.way[0] * rel[1] - line.way[1] * rel[0])) < radii
        waiting = ahead <= self.wait_m + self.THERE_M
        if waiting and self.phase.on_way and not on_way:
            self.phase = Over()
            while float((line.at - self.path[0][:2]) @ line.way) > 0.0:  # its wait, not yet arrived at
                self.path.pop(0)
            self._to(Leg.UNSENT)
            return False
        self.phase = Short(on_way)
        return waiting or super()._blocked(truth)
