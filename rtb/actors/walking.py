"""Where a mover is, its path along the world graph and its heading. A `Car` keeps to the right-hand lane of the road
(`road_*` spots), turns round only where the road ends, and stops for what is in front of it and for a car at the next
junction. Paths use the walkways, which only movers walk."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import networkx as nx
import numpy as np

from ..core.world import WorldMap

ARRIVE_M = 0.05
LANE_M = 1.65  # a car's middle, right of the road's centre line
AHEAD_M = 4.0  # a car steers for the place this far ahead in its lane
CORNER_M = 4.0  # and for the next road's lane from this far before the corner
TURN_RPS = math.radians(45.0)
JUNCTION_M = 8.0  # one car at a time is this near a junction or a road's end
ROOM_M = 6.0  # ... and it comes in only with this much room past it on its way
STOP_M = 3.5  # a car stops with its middle this far from whatever is in front of it
CLEAR_M = 0.95  # ... or is less than this to either side of its middle
CAR_R = 2.0  # a car, to another
ROOF_M = 1.7  # a robot whose middle is higher flies over a car: a car is 1.38 m high, and a drone reaches 0.25 m down


class Walker:
    def __init__(self, world: WorldMap, start: str):
        self.world = world
        self.pos = world.spot(start)
        self.yaw = 0.0
        self.behind = self.ahead = start  # the two spots it is between
        self.path: list[str] = []  # the spots still to come

    def head_to(self, spot: str, back: bool = False) -> None:
        """Takes the way to `spot` from the spot ahead, or with `back` from the one behind."""
        if back:
            self.behind, self.ahead = self.ahead, self.behind
        self.path = self.world.route(self.ahead, spot, walkways=True)

    def walk(self, speed: float, dt: float, allowed: Callable, robots: Sequence = (), cars: Sequence = ()) -> bool:
        """Advances along the path; True when it reached the path's end. `allowed(new, old)` vetoes a move."""
        budget = speed * dt
        while self.path and budget > 0:
            to = self.world.spots[self.path[0]][:2]
            d = to - self.pos[:2]
            n = float(np.linalg.norm(d))
            arrive = n <= budget + ARRIVE_M
            new = self.pos.copy()
            new[:2] = to if arrive else self.pos[:2] + d / n * budget
            if not allowed(new, self.pos):
                return False
            if n > 1e-9:
                self.yaw = math.atan2(d[1], d[0])
            self.pos = new
            if not arrive:
                return False
            self.behind = self.path.pop(0)
            if not self.path:
                return True
            self.ahead = self.path[0]
            budget -= n
        return False


class Car(Walker):
    def __init__(self, world: WorldMap, start: str):
        super().__init__(world, start)
        graph = world.movers_graph
        road = [n for n in graph if n.startswith("road_")]
        road = road if start in road else list(graph)
        near = {a: [b for b in graph[a] if b in road] for a in road}  # lists keep the map's order, the same every run
        self.at = {n: world.spots[n][:2] for n in road}
        self.joins = [n for n in road if len(near[n]) > 2]
        self.ends = [self.at[n] for n in road if len(near[n]) != 2]
        self.ways = nx.DiGraph([((a, b), (b, c)) for a in road for b in near[a] for c in near[b]
                                if c != a or len(near[b]) == 1])
        self.legs = [(start, near[start][0])]  # the stretch of road it is on, then those to come
        self.yaw = math.atan2(*(self.at[self.legs[0][1]] - self.pos[:2])[::-1])
        self.pos[:2] += LANE_M * np.array([math.sin(self.yaw), -math.cos(self.yaw)])

    def head_to(self, spot: str, back: bool = False) -> None:
        """The way to `spot` that goes on as the car faces: it can't go back."""
        routes = nx.single_source_shortest_path(self.ways, self.legs[0])
        self.legs = min((r for way, r in routes.items() if way[1] == spot), key=len)
        self.path = [b for _, b in self.legs]

    def walk(self, speed: float, dt: float, allowed: Callable, robots: Sequence = (), cars: Sequence[Car] = ()) -> bool:
        if not self.path:
            return False
        a, b = (self.at[n] for n in self.legs[0])
        to = (b - a) / math.dist(a, b)
        left = math.dist(a, b) - float((self.pos[:2] - a) @ to)
        last = len(self.legs) == 1
        if left < (CORNER_M if not last else JUNCTION_M + 0.5 if self.legs[0][1] in self.joins else ARRIVE_M):
            self.path.pop(0)  # a car sent to a junction stops short of it, out of the others' way
            if not last:
                self.legs.pop(0)
            return last
        aim = b + (AHEAD_M - left) * to + LANE_M * np.array([to[1], -to[0]]) - self.pos[:2]
        off = (math.atan2(aim[1], aim[0]) - self.yaw + math.pi) % math.tau - math.pi
        yaw = (self.yaw + max(-TURN_RPS * dt, min(TURN_RPS * dt, off)) + math.pi) % math.tau - math.pi
        x, y = math.cos(yaw), math.sin(yaw)
        new = self.pos.copy()
        speed = min(speed, TURN_RPS * AHEAD_M / (2.0 * abs(off) + 1e-6))  # as fast as it can still turn there in
        new[:2] += speed * dt * np.array([x, y])
        for at, r in [*(r for r in robots if r[0][2] < ROOF_M), *((car.pos, CAR_R) for car in cars if math.cos(car.yaw - yaw) > 0.0)]:
            dx, dy = at[0] - new[0], at[1] - new[1]
            if 0.0 < dx * x + dy * y < r + STOP_M and abs(dx * y - dy * x) < r + CLEAR_M:
                return False
        if any(math.dist(new[:2], end) < JUNCTION_M <= math.dist(self.pos[:2], end) and any(
                math.dist(car.pos[:2], end) < JUNCTION_M + (ROOM_M if car.legs[0] in self.legs[1:2] else 0.0)
                for car in cars) for end in self.ends):
            return False
        self.pos, self.yaw = new, yaw
        return False
