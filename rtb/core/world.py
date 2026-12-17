"""The engine-neutral map of a world: named spots, regions and the walkable graph between spots.

Each world has one map file, `worlds/<name>.yaml`, shared by every engine that builds the world. Engines own the
geometry; the map owns the names that cases, movers, checks and reference agents use.

`walkways` are edges only movers take (people, pets): a passage too tight for the robots' clearance, such as the gap
between a kitchen island and a counter. Robots' routes never use them; a spot on walkways alone is not a robot's.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import networkx as nx
import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from . import yamlfile
from .root import REPO  # the checkout's root, or an installed package's tree (root.py)
WORLDS_DIR = REPO / "worlds"


def _map_file(name_or_path: str | Path) -> Path:
    """The map file a world's name or path is: a shipped world's by its name, else the path, from this process's
    directory or, where no such file is, from the repository's root."""
    path = Path(name_or_path)
    if path.suffix not in (".yaml", ".yml"):
        return WORLDS_DIR / f"{name_or_path}.yaml"
    return path if path.is_absolute() or path.exists() else REPO / path


def world_key(name_or_path: str | Path) -> str:
    """A world's one name, however it was named: a shipped world's own (`house`, for `worlds/house.yaml` too), else its
    map file's path, from the repository's root or whole outside it. What a chain's id hashes, what a draw is seeded by
    and what a proof is looked up by, so a copy of a shipped map, or a map whose name begins alike, is another world."""
    path = _map_file(name_or_path).resolve()
    if path == (WORLDS_DIR / f"{path.stem}.yaml").resolve():
        return path.stem
    return path.relative_to(REPO.resolve()).as_posix() if path.is_relative_to(REPO.resolve()) else path.as_posix()


class Region(BaseModel):
    """An axis-aligned box. z bounds default to everything."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    min: tuple[float, float] | tuple[float, float, float]
    max: tuple[float, float] | tuple[float, float, float]

    def lo(self) -> np.ndarray:
        return np.array([*self.min, -math.inf][:3], dtype=float)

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
        """The box moved `dx`, `dy` metres along x and y, its heights kept."""
        d = (float(dx), float(dy))
        return Region(min=(*(v + d[k] for k, v in enumerate(self.min[:2])), *self.min[2:]),
                      max=(*(v + d[k] for k, v in enumerate(self.max[:2])), *self.max[2:]))


class MapFile(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    spots: dict[str, tuple[float, float] | tuple[float, float, float]]
    regions: dict[str, Region] = {}
    edges: list[tuple[str, str]] = []
    walkways: list[tuple[str, str]] = []  # edges for movers only (see the module docstring)

    @field_validator("edges", "walkways")
    @classmethod
    def _edges_are_pairs(cls, v):
        return [tuple(e) for e in v]


@dataclass(frozen=True)
class _Ways:
    """The map `WorldMap.travel_m` measures on (`WorldMap._ways`)."""

    at: dict[str, np.ndarray]  # each node's place: the floor spots and the doorways
    rooms: dict[str, list[str]]  # the nodes a way can start or end at in each room
    lengths: dict[str, dict[str, float]]  # between every two nodes
    paths: dict[str, dict[str, list[str]]]


def uses_place(world) -> bool:
    """Whether the cameras use Place rendering instead of a Blender layout."""
    extra = getattr(world, "extra", None) or {}
    return "layout" not in extra and "place" in extra


class WorldMap:
    """Spots, regions and a distance-weighted graph of walkable connections between spots."""

    def __init__(self, data: MapFile):
        self.name = data.name
        self.spots = {k: np.array([*v, 0.0][:3], dtype=float) for k, v in data.spots.items()}
        self.regions = dict(data.regions)
        self.extra = {k: v for k, v in (data.model_extra or {}).items()}
        self._add_mat()
        self.graph = nx.Graph()
        self.graph.add_nodes_from(self.spots)
        for a, b in data.edges:
            for s in (a, b):
                if s not in self.spots:
                    raise ValueError(f"world {self.name}: edge names unknown spot {s!r}")
            self.graph.add_edge(a, b, weight=float(np.linalg.norm(self.spots[a][:2] - self.spots[b][:2])))
        self.movers_graph = self.graph.copy()  # the robots' graph plus the walkways
        for a, b in data.walkways:
            for s in (a, b):
                if s not in self.spots:
                    raise ValueError(f"world {self.name}: walkway names unknown spot {s!r}")
            self.movers_graph.add_edge(a, b, weight=float(np.linalg.norm(self.spots[a][:2] - self.spots[b][:2])))
        self.walkways = list(data.walkways)
        # spots on walkways and no robot edge: where only movers go
        self.walkway_spots = {s for e in data.walkways for s in e} - {s for e in data.edges for s in e}
        for name in self._choices():
            if name in self.spots or name in self.regions:
                raise ValueError(f"world {self.name}: per-seed thing {name!r} also names a spot or region")
        self._place_choices(None)
        self._add_stations()

    def _add_mat(self) -> None:
        """A layout with a `mat` gets a spot and a region of that name: the mat's centre and its box. A map that
        writes either itself is refused, so the mat has one owner (rtb/core/layout.py)."""
        from .layout import MAT, Layout, mat_box

        raw = self.extra.get("layout") or {}
        if raw.get("mat") is None:
            return
        if MAT in self.spots or MAT in self.regions:
            raise ValueError(f"world {self.name}: a spot or region named {MAT!r}; `layout.mat` derives them")
        layout = Layout.from_dict(raw)
        x0, y0, x1, y1 = mat_box(layout)
        self.spots[MAT] = np.array([*layout.mat, 0.0], dtype=float)
        self.regions[MAT] = Region(min=(x0, y0), max=(x1, y1))

    def _add_stations(self) -> None:
        """Each station's spots and its tray's region (rtb/core/stations.py), after the map's own and off the graph: a
        spot with a height is a place on furniture, where no robot drives. A name the map has already is refused."""
        from .stations import map_names, stations_in

        for name, station in stations_in(self).items():
            spots, regions = map_names(name, station)
            taken = sorted((set(spots) | set(regions)) & (set(self.spots) | set(self.regions)))
            if taken:
                raise ValueError(f"world {self.name}: station {name} names {', '.join(taken)}, which the map has")
            self.spots |= spots
            self.regions |= {k: Region(min=lo, max=hi) for k, (lo, hi) in regions.items()}

    def _choices(self) -> dict:
        return (self.extra.get("layout") or {}).get("choices") or {}

    @property
    def per_seed(self) -> set[str]:
        """Names of the spots and regions that move with the seed (the layout's per-seed things)."""
        return set(self._choices())

    def _place_choices(self, seed: int | None) -> None:
        """Each per-seed thing of the layout (`choices`) gets a spot and a region named after it, at its place for
        this seed: the spot is the map spot beside that place, joined to it; the region is near_m around it."""
        from .layout import Layout, choice_index, choice_region

        if not self._choices():
            return
        layout = Layout.from_dict(self.extra["layout"])
        for name, c in layout.choices.items():
            k = choice_index(name, seed, len(c["at"]))
            beside = c["at"][k][3]
            if beside not in self.spots or beside in layout.choices:
                raise ValueError(f"world {self.name}: {name} place {k} names unknown spot {beside!r}")
            for g in (self.graph, self.movers_graph):  # movers may head for it too
                if name in g:
                    g.remove_node(name)
                g.add_edge(name, beside, weight=0.0)
            self.spots[name] = self.spots[beside].copy()
            x0, y0, x1, y1 = choice_region(layout, name, k)
            self.regions[name] = Region(min=(x0, y0), max=(x1, y1))

    def for_seed(self, seed: int | None) -> "WorldMap":
        """This map with its per-seed things where `seed` puts them (a copy; the map itself without any)."""
        if not self._choices():
            return self
        out = copy.copy(self)
        out.__dict__.pop("_ways", None)  # worked out from this seed's spots, on first use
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
        """The nearest floor spot. A spot with a height (an object's place on a table) is not on
        the walkable graph, so a route never starts there; nor, for a robot, does a spot on walkways alone. With
        `room`, the nearest one inside that room, and the nearest anywhere if the room has none."""
        p = np.asarray(p, dtype=float)[:2]
        floor = [s for s, v in self.spots.items()
                 if v[2] == 0.0 and (walkways or s not in self.walkway_spots)] or list(self.spots)
        if room is not None:
            floor = [s for s in floor if self.room_of(self.spots[s]) == room] or floor
        return min(floor, key=lambda s: float(np.linalg.norm(self.spots[s][:2] - p)))

    def room_of(self, p) -> str | None:
        """The room of the layout (`layout.rooms`, the first that holds the point) a point is in; None for a world
        without rooms or a point outside them."""
        x, y = float(p[0]), float(p[1])
        for name, (x0, y0, x1, y1) in ((self.extra.get("layout") or {}).get("rooms") or {}).items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                return name
        return None

    def travel_m(self, p, target, z: tuple[float, float] | None = None) -> float:
        """How far a body at `p` has to go to reach `target`, a point or a `Region` (the distance to where it enters
        the box; 0 inside it), plus the vertical gap to the band `z` (and to the region's own heights, where it has
        them) when `p` has a height.

        Between two rooms of the layout the way goes through the map's doorways, as a robot does: straight within a room
        to a doorway or a floor spot, on through the rooms between, and straight on to the target (a region's centre), by
        whichever makes it shortest (`_ways`). A robot just behind a wall from its goal is not near it, and the way does
        not jump when the robot passes a spot or a doorway. Within one room, in a world without rooms, or with no route,
        it is the straight line."""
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
        """The horizontal distance of `travel_m`: a polyline from `a` to `goal` (`box`: until it first enters it)."""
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
        """`travel_m`'s map: the robots' floor spots and edges, each edge between two rooms cut by a doorway where it
        passes from one room into the next, and each doorway joined straight to the other nodes of the rooms it opens on
        (a room is a rectangle, so a straight line within one stays in it). A robot crossing a doorway has that node on
        either side of it, so its way doesn't jump there: tied to the map's spots alone, one step through a door changed
        the way by up to 11 m (9 November)."""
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
        """Where a straight line from `p` to `q` passes from one room into the next: its share of the way, and the rooms
        on either side."""
        rects = ((self.extra.get("layout") or {}).get("rooms") or {}).values()
        shares = sorted({(side - p[i % 2]) / (q[i % 2] - p[i % 2]) for rect in rects for i, side in enumerate(rect)
                         if q[i % 2] != p[i % 2]})
        eps = 1e-6 / float(np.linalg.norm(q - p))
        found = []
        for t in shares:
            if 0.0 <= t <= 1.0:
                before, after = self.room_of(p + (t - eps) * (q - p)), self.room_of(p + (t + eps) * (q - p))
                if before != after:
                    found.append((t, {before, after} - {None}))
        return found

    def route(self, start: str, goal: str, walkways: bool = False) -> list[str]:
        return nx.shortest_path(self.movers_graph if walkways else self.graph, start, goal, weight="weight")

    def road_path_points(self, start_xy, goal: str) -> list[np.ndarray]:
        """Waypoints strictly along the asphalt `road_*` subgraph for road vehicles (`kind == "car"`).

        Projects `start_xy` onto the nearest `road_*` edge `(u, v)` and routes cleanly via whichever endpoint
        (`u` or `v`) minimizes total on-road distance to `goal`. Guarantees mid-edge rerouting (e.g. evasive
        maneuvers) never snaps onto nearby pedestrian sidewalk nodes or cuts diagonally across street corners.
        Falls back to `path_points(..., walkways=True)` if the world has no connected `road_*` subgraph.
        """
        start_xy = np.asarray(start_xy, dtype=float)[:2]
        road_nodes = {n for n in self.movers_graph.nodes if str(n).startswith("road_")}
        if not road_nodes or goal not in road_nodes:
            return self.path_points(start_xy, goal, walkways=True)

        g = self.movers_graph.subgraph(road_nodes)
        # Find nearest road edge (u, v) by point-to-segment distance
        best_edge: tuple[str, str] | None = None
        best_seg_d = math.inf
        for u, v in g.edges():
            pu = self.spots[u][:2]
            pv = self.spots[v][:2]
            ab = pv - pu
            l2 = float(np.dot(ab, ab))
            t = 0.0 if l2 < 1e-12 else float(np.clip(np.dot(start_xy - pu, ab) / l2, 0.0, 1.0))
            proj = pu + t * ab
            d = float(np.linalg.norm(start_xy - proj))
            if d < best_seg_d:
                best_seg_d = d
                best_edge = (u, v)

        candidates: list[str] = list(best_edge) if best_edge is not None else [
            min(road_nodes, key=lambda s: float(np.linalg.norm(self.spots[s][:2] - start_xy)))
        ]
        best_names: list[str] | None = None
        best_cost = math.inf
        for entry in candidates:
            try:
                names = nx.shortest_path(g, entry, goal, weight="weight")
                path_len = nx.shortest_path_length(g, entry, goal, weight="weight")
            except nx.NetworkXNoPath:
                continue
            total = float(np.linalg.norm(self.spots[entry][:2] - start_xy)) + float(path_len)
            if total < best_cost:
                best_cost = total
                best_names = names

        if not best_names:
            return self.path_points(start_xy, goal, walkways=True)
        pts = [self.spot(n) for n in best_names]
        # Skip first waypoint only if we are already sitting directly on top of it
        if len(pts) >= 2 and float(np.linalg.norm(pts[0][:2] - start_xy)) <= 0.25:
            pts = pts[1:]
        return pts

    def path_points(self, start_xy, goal: str, walkways: bool = False) -> list[np.ndarray]:
        """Waypoints from a position to a spot: via the nearest spot, then along the graph (with the walkways: a
        mover's path).

        The nearest spot is skipped when the next spot on the route is closer than it, so a mover or robot standing
        between two spots does not walk back first.
        """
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


def enters(p: np.ndarray, q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float | None:
    """Where, as a share of the way from `p` to `q`, a segment first lies in the box [lo, hi]; None if it never does."""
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
