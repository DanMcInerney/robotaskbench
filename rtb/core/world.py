"""The map of a world, `worlds/<name>.yaml`: named spots, regions and the walkable graph between spots. The engines own
the geometry; the map owns the names that cases, movers, checks and references use.

`walkways` are edges for movers only: passages too tight for a robot.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import networkx as nx
import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from . import yamlfile
from .root import REPO
WORLDS_DIR = REPO / "worlds"


def _map_file(name_or_path: str | Path) -> Path:
    """A world's map file, by a shipped world's name or by a path, from here or else from the repository's root."""
    path = Path(name_or_path)
    if path.suffix not in (".yaml", ".yml"):
        return WORLDS_DIR / f"{name_or_path}.yaml"
    return path if path.is_absolute() or path.exists() else REPO / path


def world_key(name_or_path: str | Path) -> str:
    """A world's one name, however it was named: a shipped world's own, else its map file's path. Ids, draws and proofs
    go by it, so a copy of a shipped map is another world."""
    path = _map_file(name_or_path).resolve()
    if path == (WORLDS_DIR / f"{path.stem}.yaml").resolve():
        return path.stem
    return path.relative_to(REPO.resolve()).as_posix() if path.is_relative_to(REPO.resolve()) else path.as_posix()


class Region(BaseModel):
    """An axis-aligned box in metres. With no z it has every height."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    min: tuple[float, float] | tuple[float, float, float]
    max: tuple[float, float] | tuple[float, float, float]

    def lo(self) -> np.ndarray:
        """The box's lower corner; below the ground if it stands there, since a body at rest sinks a little into it."""
        x, y, z = [*self.min, -math.inf][:3]
        return np.array([x, y, -math.inf if z == 0.0 else z], dtype=float)

    def hi(self) -> np.ndarray:
        return np.array([*self.max, math.inf][:3], dtype=float)

    def contains(self, p) -> bool:
        p = np.asarray(p, dtype=float)
        if p.shape[0] == 2:
            p = np.array([p[0], p[1], 0.0])
        return bool(np.all(p >= self.lo()) and np.all(p <= self.hi()))

    def center(self) -> np.ndarray:
        lo, hi = np.array(self.min[:2], dtype=float), np.array(self.max[:2], dtype=float)
        return np.array([*(lo + hi) / 2, 0.0])

    def moved(self, dx: float, dy: float) -> "Region":
        d = (float(dx), float(dy))
        return Region(min=(*(v + d[k] for k, v in enumerate(self.min[:2])), *self.min[2:]),
                      max=(*(v + d[k] for k, v in enumerate(self.max[:2])), *self.max[2:]))


class MapFile(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    spots: dict[str, tuple[float, float] | tuple[float, float, float]]
    regions: dict[str, Region] = {}
    edges: list[tuple[str, str]] = []
    walkways: list[tuple[str, str]] = []  # for movers only

    @field_validator("edges", "walkways")
    @classmethod
    def _edges_are_pairs(cls, v):
        return [tuple(e) for e in v]


@dataclass(frozen=True)
class _Ways:
    """What `WorldMap.travel_m` measures on."""

    at: dict[str, np.ndarray]  # each floor spot and doorway
    rooms: dict[str, list[str]]  # each room's nodes
    lengths: dict[str, dict[str, float]]
    paths: dict[str, dict[str, list[str]]]


ON_LINE_M = 1e-3  # a point this near a room's wall is on it


class WorldMap:
    def __init__(self, data: MapFile):
        self.name = data.name
        self.spots = {k: np.array([*v, 0.0][:3], dtype=float) for k, v in data.spots.items()}
        self.regions = dict(data.regions)
        self.extra = {k: v for k, v in (data.model_extra or {}).items()}
        self._add_rooms()
        self.graph = nx.Graph()
        self.graph.add_nodes_from(self.spots)
        for a, b in data.edges:
            for s in (a, b):
                if s not in self.spots:
                    raise ValueError(f"world {self.name}: edge names unknown spot {s!r}")
            self.graph.add_edge(a, b, weight=float(np.linalg.norm(self.spots[a][:2] - self.spots[b][:2])))
        self.movers_graph = self.graph.copy()  # with the walkways
        for a, b in data.walkways:
            for s in (a, b):
                if s not in self.spots:
                    raise ValueError(f"world {self.name}: walkway names unknown spot {s!r}")
            self.movers_graph.add_edge(a, b, weight=float(np.linalg.norm(self.spots[a][:2] - self.spots[b][:2])))
        self.walkways = list(data.walkways)
        self.walkway_spots = {s for e in data.walkways for s in e} - {s for e in data.edges for s in e}
        for name in self._choices():
            if name in self.spots or name in self.regions:
                raise ValueError(f"world {self.name}: per-seed thing {name!r} also names a spot or region")
        self._place_choices(None)
        self._add_stations()

    def _add_rooms(self) -> None:
        """A place's rooms are regions, each the box round its outline. A map that gives one another box is refused, so
        no robot inside a room's walls is judged outside it."""
        place, rooms = self.extra.get("place"), {}
        for room in (place.get("rooms") or []) if isinstance(place, dict) else []:
            x, y = zip(*((round(float(v[0]), 3), round(float(v[1]), 3)) for v in room["vertices"]))
            outline = Region(min=(min(x), min(y)), max=(max(x), max(y)))
            if self.regions.get(room["name"], outline) != outline:
                raise ValueError(f"world {self.name}: region {room['name']!r} is not that room's outline, "
                                 f"{outline.min} to {outline.max}: leave it out, or call a smaller area something else")
            rooms[room["name"]] = outline
        self.regions = rooms | self.regions

    def _add_stations(self) -> None:
        """Each station's spots and its tray's region. They are off the graph: no robot drives onto furniture."""
        from .stations import map_names, stations_in

        for name, station in stations_in(self).items():
            spots, regions = map_names(name, station)
            taken = sorted((set(spots) | set(regions)) & (set(self.spots) | set(self.regions)))
            if taken:
                raise ValueError(f"world {self.name}: station {name} names {', '.join(taken)}, which the map has")
            self.spots |= spots
            self.regions |= {k: Region(min=lo, max=hi) for k, (lo, hi) in regions.items()}

    def _choices(self) -> dict:
        return (self.extra.get("place") or {}).get("choices") or {}

    @property
    def per_seed(self) -> set[str]:
        """The spots and regions that move with the seed."""
        return set(self._choices())

    def _place_choices(self, seed: int | None) -> None:
        """Each thing the seed places gets a spot, the map's own beside it, and a region, `near_m` around it."""
        for name, choice in self._choices().items():
            stand = stand_of(name, choice, seed)
            beside = stand["spot"]
            if beside not in self.spots or beside in self._choices():
                raise ValueError(f"world {self.name}: {name} stands by the unknown spot {beside!r}")
            for g in (self.graph, self.movers_graph):
                if name in g:
                    g.remove_node(name)
                g.add_edge(name, beside, weight=0.0)
            self.spots[name] = self.spots[beside].copy()
            (x, y), near, (wide, deep) = stand["at"], choice.get("near_m", 1.5), self.extra["place"]["size"]
            self.regions[name] = Region(min=(max(0.0, x - near), max(0.0, y - near)),
                                        max=(min(wide, x + near), min(deep, y + near)))

    def for_seed(self, seed: int | None) -> "WorldMap":
        if not self._choices():
            return self
        out = copy.copy(self)
        out.__dict__.pop("_ways", None)  # this seed has its own
        out.spots, out.regions, out.graph = dict(self.spots), dict(self.regions), self.graph.copy()
        out.movers_graph = self.movers_graph.copy()
        out._place_choices(seed)
        return out

    @classmethod
    def load(cls, name_or_path: str | Path) -> "WorldMap":
        path = _map_file(name_or_path)
        wm = cls(MapFile.model_validate(yamlfile.load(path)))
        wm.extra.setdefault("_source_dir", str(path.resolve().parent))
        return wm

    def spot(self, name: str) -> np.ndarray:
        try:
            return self.spots[name].copy()
        except KeyError:
            raise KeyError(f"world {self.name}: no spot {name!r}") from None

    def region(self, name: str) -> Region:
        try:
            return self.regions[name]
        except KeyError:
            raise KeyError(f"world {self.name}: no region {name!r}") from None

    def nearest_spot(self, p, walkways: bool = False, room: str | None = None) -> str:
        """The nearest floor spot, inside `room` if it has one. For a robot, a spot on walkways alone is none."""
        p = np.asarray(p, dtype=float)[:2]
        floor = [s for s, v in self.spots.items()
                 if v[2] == 0.0 and (walkways or s not in self.walkway_spots)] or list(self.spots)
        if room is not None:
            floor = [s for s in floor if self.room_of(self.spots[s]) == room] or floor
        return min(floor, key=lambda s: float(np.linalg.norm(self.spots[s][:2] - p)))

    @cached_property
    def rooms(self) -> dict[str, tuple[float, float, float, float]]:
        """Each room's box, `(x0, y0, x1, y1)`, the smallest first, since one can stand inside another."""
        boxes = {}
        for room in (self.extra.get("place") or {}).get("rooms") or []:
            xs, ys = zip(*(v[:2] for v in room["vertices"]))
            boxes[room["name"]] = (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))
        return dict(sorted(boxes.items(), key=lambda b: (b[1][2] - b[1][0]) * (b[1][3] - b[1][1])))

    def room_of(self, p) -> str | None:
        """The room a point is in; on a wall line the larger, so a way along a wall isn't in the room at its corner."""
        x, y = float(p[0]), float(p[1])
        for off in (ON_LINE_M, 0.0):
            for name, (x0, y0, x1, y1) in self.rooms.items():
                if x0 + off <= x <= x1 - off and y0 + off <= y <= y1 - off:
                    return name
        return None

    def travel_m(self, p, target, z: tuple[float, float] | None = None) -> float:
        """How far a body at `p` has to go to reach `target`, a point or a `Region` (0 inside it), plus the height
        missing to the band `z`. Between rooms it is the shortest way through doorways, so a robot behind a wall from
        its goal is not near it, and it never jumps on the way. Otherwise it is the straight line."""
        p = np.asarray(p, dtype=float)
        box = target if isinstance(target, Region) else None
        goal = box.center()[:2] if box is not None else np.asarray(target, dtype=float)[:2]
        way = self._way(p[:2], goal, box)
        if len(p) < 3:
            return way
        lo, hi = (-math.inf, math.inf) if z is None else z
        if box is not None:
            lo, hi = max(lo, float(box.lo()[2])), min(hi, float(box.hi()[2]))
        return way + max(0.0, lo - float(p[2]), float(p[2]) - hi)

    def _way(self, a: np.ndarray, goal: np.ndarray, box: Region | None) -> float:
        """The horizontal distance of `travel_m`; with `box`, until the way first enters it."""
        room_a, room_b = self.room_of(a), self.room_of(goal)
        line = [a, goal]
        if room_a is not None and room_b is not None and room_a != room_b:
            ways, best = self._ways, math.inf
            for first in ways.rooms.get(room_a) or [self.nearest_spot(a, room=room_a)]:
                out = float(np.linalg.norm(ways.at[first] - a))
                for last in ways.rooms.get(room_b) or [self.nearest_spot(goal, room=room_b)]:
                    if last in ways.lengths[first]:
                        total = out + ways.lengths[first][last] + float(np.linalg.norm(ways.at[last] - goal))
                        if total < best:
                            best, line = total, [a, *(ways.at[n] for n in ways.paths[first][last]), goal]
        if box is None:
            return sum(float(np.linalg.norm(q - p)) for p, q in zip(line, line[1:]))
        lo, hi = np.array(box.min[:2], dtype=float), np.array(box.max[:2], dtype=float)
        if len(line) > 2:  # a way along a room's wall has not entered it
            lo, hi = lo + 1e-6, hi - 1e-6
        walked = 0.0
        for p, q in zip(line, line[1:]):
            t = enters(p, q, lo, hi)
            length = float(np.linalg.norm(q - p))
            if t is not None:
                return walked + t * length
            walked += length
        return walked

    @cached_property
    def _ways(self) -> _Ways:
        """`travel_m`'s map: the robots' floor spots and edges, with a node at each doorway an edge passes, joined
        straight to every node of the rooms it opens on, which are rectangles."""
        at = {n: v[:2] for n, v in self.spots.items() if v[2] == 0.0 and n not in self.walkway_spots}
        rooms: dict[str, list[str]] = {}
        for n, p in at.items():
            if (room := self.room_of(p)) is not None:
                rooms.setdefault(room, []).append(n)
        g = nx.Graph()
        g.add_nodes_from(at)
        doorways: list[tuple[str, set[str]]] = []
        for u, v, data in self.graph.edges(data=True):
            if u not in at or v not in at:
                continue
            if self.room_of(at[u]) == self.room_of(at[v]):
                g.add_edge(u, v, weight=data["weight"])
                continue
            chain = [u]
            for t, sides in self._doorways_on(at[u], at[v]):
                chain.append(f"doorway {len(doorways)}")
                at[chain[-1]] = at[u] + t * (at[v] - at[u])
                doorways.append((chain[-1], sides))
            chain.append(v)
            g.add_weighted_edges_from((p, q, float(np.linalg.norm(at[p] - at[q]))) for p, q in zip(chain, chain[1:]))
        for door, sides in doorways:
            for room in sides:
                rooms.setdefault(room, []).append(door)
        for door, sides in doorways:
            for other in {n for room in sides for n in rooms[room]} - {door}:
                g.add_edge(door, other, weight=float(np.linalg.norm(at[door] - at[other])))
        lengths, paths = {}, {}
        for n, (length, path) in nx.all_pairs_dijkstra(g, weight="weight"):
            lengths[n], paths[n] = length, path
        return _Ways(at, rooms, lengths, paths)

    def _doorways_on(self, p: np.ndarray, q: np.ndarray) -> list[tuple[float, set[str]]]:
        """Where a line passes from one room into the next: its share of the way, and the rooms on either side."""
        rects = self.rooms.values()
        shares = sorted({(side - p[i % 2]) / (q[i % 2] - p[i % 2]) for rect in rects for i, side in enumerate(rect)
                         if q[i % 2] != p[i % 2]})
        eps = 2 * ON_LINE_M / float(np.linalg.norm(q - p))
        found = []
        for t in shares:
            if 0.0 <= t <= 1.0:
                before, after = self.room_of(p + (t - eps) * (q - p)), self.room_of(p + (t + eps) * (q - p))
                if before != after:
                    found.append((t, {before, after} - {None}))
        return found

    def route(self, start: str, goal: str, walkways: bool = False) -> list[str]:
        return nx.shortest_path(self.movers_graph if walkways else self.graph, start, goal, weight="weight")

    def path_points(self, start_xy, goal: str, walkways: bool = False) -> list[np.ndarray]:
        """Waypoints from a position to a spot, along the graph. The nearest spot is skipped where the next is closer
        than it, so that nobody first walks back."""
        start_xy = np.asarray(start_xy, dtype=float)[:2]
        names = self.route(self.nearest_spot(start_xy, walkways), goal, walkways)
        pts = [self.spot(n) for n in names]
        if len(pts) >= 2:
            d_first = np.linalg.norm(pts[0][:2] - start_xy)
            d_second = np.linalg.norm(pts[1][:2] - start_xy)
            d_edge = np.linalg.norm(pts[1][:2] - pts[0][:2])
            if d_second < d_edge and d_first > 1e-6:
                pts = pts[1:]
        return pts


def stand_of(name: str, choice: dict, seed: int | None) -> dict:
    """Where a seed puts one of a place's `choices`; the same in every process."""
    stands = choice["stands"]
    return stands[0 if seed is None else random.Random(f"{name}:{seed}").randrange(len(stands))]


def enters(p: np.ndarray, q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float | None:
    """Where, as a share of the way from `p` to `q`, a segment first lies in the box [lo, hi]."""
    t0, t1 = 0.0, 1.0
    for k in range(2):
        d = q[k] - p[k]
        if abs(d) < 1e-12:
            if not lo[k] <= p[k] <= hi[k]:
                return None
            continue
        a, b = (lo[k] - p[k]) / d, (hi[k] - p[k]) / d
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return t0 if t0 <= t1 else None
