"""The crossing reference: a route across the ways of people who walk through a robot that stands on their line. It goes
over each line when its person will be away the longest."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .route import RouteReference, unknown_names


def unknown_crossing_names(case, world) -> list[str]:
    movers, crossings = {m.name for m in case.movers}, case.reference.get("crossings", {})
    return (unknown_names(case, world) + [f"reference crossing spot {s}" for s in crossings if s not in world.spots]
            + [f"reference crossing mover {m}" for m in crossings.values() if m not in movers])


@dataclass(frozen=True, eq=False)
class Line:
    """Where the mover `who` crosses the robot's way: at `at`, the way going along `way` (a unit vector)."""

    who: str
    at: np.ndarray
    way: np.ndarray


class CrossingReference(RouteReference):
    """Walks a route to `goal` across the lines of the people in `crossings`, by the spot that each crosses at.

    It waits `wait_m` short of a line until its person steps off the robot's way: they will be gone to their room and
    back. It never goes while they stand in their room, since they may set off at any moment. `hold_max_s` caps a wait:
    give it more than the longest time between two crossings.

        reference: {kind: crossing, crossings: {<spot>: <mover>}, wait_m: 1.1, goal: <spot>, and a route's own keys}"""

    STRAIGHT_M = 0.05  # the way runs straight through a spot that it passes this near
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
        self.crosses = False  # going over the next line: nothing holds the robot until it is past it
        self.on_way = False  # whether that line's person was on the robot's way at the last tick

    def _blocked(self, truth) -> bool:
        if truth is None or not self.lines:
            return super()._blocked(truth)
        line = self.lines[0]
        radii = truth.radius.get(self.entity, 0.0) + truth.radius.get(line.who, 0.0)
        ahead = float((line.at - truth.pos[self.entity][:2]) @ line.way)
        if self.crosses:
            if ahead > -(radii + self.clear_m):
                return False
            self.lines.pop(0)
            self.crosses = self.on_way = False
            self.held_s = 0.0
            return self._blocked(truth)
        rel = truth.pos[line.who][:2] - line.at
        was, self.on_way = self.on_way, abs(float(line.way[0] * rel[1] - line.way[1] * rel[0])) < radii
        waiting = ahead <= self.wait_m + self.THERE_M
        if waiting and was and not self.on_way:
            self.crosses = True
            while float((line.at - self.path[0][:2]) @ line.way) > 0.0:  # its wait, not yet arrived at
                self.path.pop(0)
            self.sent = False
            return False
        return waiting or super()._blocked(truth)
