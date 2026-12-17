"""The city (worlds/city.yaml): a crop of Cincinnati's core around Fountain Square, made from DroneRTS's OpenStreetMap
data.

    uv run python -m rtb.blender.city            # worlds/city-source.json -> worlds/city.yaml
    uv run python -m rtb.blender.city --reduce   # DroneRTS's city-research.json at SOURCE -> worlds/city-source.json

- **reduce** downloads DroneRTS's `city-research.json` at a pinned revision, checked by its sha256, into the cache, and
  keeps what reaches the crop as it is (footprints and road centre lines in latitude and longitude, OSM ids, heights and
  their basis) with the dataset's attribution: `worlds/city-source.json`, under the ODbL (NOTICE).
- **make** turns that file into the world's map file. It is the only writer of worlds/city.yaml: edit this module, not
  the YAML (tests/test_city.py makes it again and compares).

How the data becomes a layout:
- **The plane** is DroneRTS's own (its `projection`: metres east and north of its origin), turned by ANGLE_DEG so the
  street grid runs along x and y, since a layout takes axis-aligned walls and rectangles. 11.0 degrees is the grid's
  angle in the data itself: the length-weighted mean bearing of the road segments (and of the building edges) within
  300 m of the square, modulo 90; 94% of the road length lies within 5 degrees of it.
- **The crop** (CROP) is 120 x 90 m in that frame, the plan's size, with the junction of
  Vine and Fifth Streets in its west: the Carew Tower's corner (south-west), The Foundry across West Fifth (north-west),
  The Westin along East Fifth's south side, and the south-west two thirds of Fountain Square's plaza, north of East
  Fifth. Fountain Square is about 107 x 107 m of open ground between fronts in the data (Vine and Fifth included), so a
  crop of 120 x 90 m centred on it holds almost no front; this one has fronts on both sides of three streets. The
  Fifth Third Center, the square's east side, is 16 m past the crop.
- **Buildings** are drawn on a 0.5 m grid (CELL): a cell belongs to the tallest footprint over its centre. Open cells
  that no street reaches, and gaps narrower than MIN_GAP_M between two buildings, join a building; a front a cell out of
  line with the front it continues is put back on its line (`Grid._straighten`). Each building is a block: wall lines
  in a style of its own (its height in the data, its material) where it faces the street, a party wall where it rises
  above a lower neighbour, a cut face at the crop's edge, and a roof slab. A front has shop windows cut in its ground
  floor, closed doors where DOORS puts them, and a dark pane on its face for each window of the storeys above, up to
  its roof. There are no interiors.
- **Streets:** a carriageway is centred on its OSM centre line, as wide as the data says (18 m, "estimated paved road
  width") but narrowed to leave a sidewalk of SIDEWALK_M at least against every front it passes. Everything else open is
  paving; Fountain Square's own outline (estimated in the data) is the plaza's. As on the street, the kerbs are flush.
- **What RTB adds, not from the data:** the street furniture (lamps, parked cars under covers, benches, bins, planted
  trees), the road markings, the signs, the fountain (Fountain Square's Tyler Davidson Fountain, a plinth and a basin
  at the plaza's middle, not mapped in the data), the materials and the windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
import yaml

from . import cache_dir

from ..core.root import REPO as ROOT  # noqa: E402
REDUCED = ROOT / "worlds" / "city-source.json"
WORLD = ROOT / "worlds" / "city.yaml"
SOURCE = {"repo": "https://github.com/DanMcInerney/DroneRTS", "path": "city-research.json",
          "revision": "c6cf1674b02977ce5dbb8346c4127553cdef7f7c",  # the commit that last changed the file
          "sha256": "6e8036a72455f6a633f7668e0b54aca871290ba8e91cb687ce17a1399c1429c3"}
ANGLE_DEG = 11.0
CROP = (-130.0, -62.0, 120.0, 90.0)  # (u0, v0, width, depth) in the turned frame, metres from DroneRTS's origin
CELL = 0.5
MIN_GAP_M = 1.5
JOG_M = 5.0
SIDEWALK_M = 3.0
OPEN, OUT = -1, -2  # a cell's owner: no building; beyond the crop


# ---------------------------------------------------------------------------------------------- the data
def _fetch() -> dict:
    """DroneRTS's file at SOURCE's revision, from the cache or GitHub, refused unless its sha256 matches."""
    path = cache_dir("city") / f"city-research-{SOURCE['revision'][:12]}.json"
    if not path.exists():
        url = SOURCE["repo"].replace("github.com", "raw.githubusercontent.com") + \
            f"/{SOURCE['revision']}/{SOURCE['path']}"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rtb-city"}),
                                    timeout=60) as r:
            data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != SOURCE["sha256"]:
            raise RuntimeError(f"{url}: sha256 {got}, expected {SOURCE['sha256']}")
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE["sha256"]:
        raise RuntimeError(f"{path}: not the file at {SOURCE['revision']}; delete it to fetch again")
    return json.loads(data)


class Frame:
    """DroneRTS's local plane (its `projection`), turned by ANGLE_DEG and moved so the crop starts at (0, 0)."""

    def __init__(self, origin: dict, projection: dict):
        self.lat0, self.lon0 = origin["lat"], origin["lon"]
        self.m_lat, self.m_lon = projection["metersPerDegreeLatitude"], projection["metersPerDegreeLongitude"]
        a = math.radians(ANGLE_DEG)
        self.c, self.s = math.cos(a), math.sin(a)

    def uv(self, lat: float, lon: float) -> tuple[float, float]:
        e, n = (lon - self.lon0) * self.m_lon, (lat - self.lat0) * self.m_lat
        return e * self.c + n * self.s, -e * self.s + n * self.c

    def xy(self, pts) -> np.ndarray:
        return np.array([self.uv(*p) for p in pts]) - np.array(CROP[:2])


def _reaches_crop(xy: np.ndarray, margin: float = 5.0) -> bool:
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    return bool(hi[0] >= -margin and lo[0] <= CROP[2] + margin and hi[1] >= -margin and lo[1] <= CROP[3] + margin)


def reduce() -> dict:
    """What of the source reaches the crop, unchanged, with its provenance."""
    src = _fetch()
    frame = Frame(src["origin"], src["projection"])

    def ll(pts):
        return [(p["lat"], p["lon"]) for p in pts]

    keep = {"buildings": [], "roads": [], "squares": []}
    for kind, items in (("landmark", src["landmarks"]), ("building", src["buildings"])):
        for b in items:
            if _reaches_crop(frame.xy(ll(b["footprint"]))):
                keep["buildings"].append({"id": b["id"], "osm_id": b["osmId"], "name": b["name"], "kind": kind,
                                          "height_m": b["heightM"], "height_basis": b.get("heightBasis", "sourced"),
                                          "footprint": [[p["lat"], p["lon"]] for p in b["footprint"]]})
    for r in src["roads"]:
        if len(r["points"]) > 1 and _reaches_crop(frame.xy(ll(r["points"]))) and r["kind"] not in ("corridor",
                                                                                                     "bus_stop"):
            keep["roads"].append({"id": r["id"], "name": r["name"], "kind": r["kind"], "width_m": r["widthM"],
                                  "points": [[p["lat"], p["lon"]] for p in r["points"]]})
    for p in src["parks"]:
        if _reaches_crop(frame.xy(ll(p["points"]))):
            keep["squares"].append({"id": p["id"], "name": p["name"], "points": [[q["lat"], q["lon"]] for q in p["points"]]})
    return {"source": {**SOURCE, "title": src["title"], "retrieved_at": src["retrievedAt"],
                       "osm_base": src["collection"]["osmBaseTimestamp"], "attribution": src["attribution"],
                       "licence": src["datasetLicense"], "licence_url": src["licenseUrl"]},
            "origin": src["origin"], "projection": {k: src["projection"][k] for k in
                                                     ("type", "metersPerDegreeLatitude", "metersPerDegreeLongitude")},
            **keep}


# ---------------------------------------------------------------------------------------------- the grid
def _inside(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd test of points against a polygon."""
    out = np.zeros(px.shape, dtype=bool)
    x0, y0 = poly[-1]
    for x1, y1 in poly:
        crosses = (y0 > py) != (y1 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
        out ^= crosses & (px < at)
        x0, y0 = x1, y1
    return out


def _components(mask: np.ndarray) -> np.ndarray:
    """4-connected components of a mask: a label per cell (-1 off the mask)."""
    label = np.full(mask.shape, -1, dtype=int)
    n = 0
    for start in zip(*np.nonzero(mask)):
        if label[start] >= 0:
            continue
        label[start] = n
        todo = deque([start])
        while todo:
            i, j = todo.popleft()
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a, b] and label[a, b] < 0:
                    label[a, b] = n
                    todo.append((a, b))
        n += 1
    return label


def _runs(row: np.ndarray):
    """(start, end) of each run of True in a 1-D mask, end exclusive."""
    d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """A mask cut into rectangles of cells, (i0, j0, i1, j1) end exclusive: runs along x, grown along y while the same
    run repeats."""
    mask = mask.copy()
    out = []
    for j in range(mask.shape[1]):
        for i0, i1 in _runs(mask[:, j]):
            j1 = j + 1
            while j1 < mask.shape[1] and mask[i0:i1, j1].all() and (i0 == 0 or not mask[i0 - 1, j1]) and (
                    i1 == mask.shape[0] or not mask[i1, j1]):
                j1 += 1
            mask[i0:i1, j:j1] = False
            out.append((int(i0), int(j), int(i1), int(j1)))
    return out


class Grid:
    """The crop's cells: `owner` is a building's index or -1 (open); `road` marks the carriageways; `plaza` the square."""

    def __init__(self, data: dict):
        self.frame = Frame(data["origin"], data["projection"])
        self.nx, self.ny = round(CROP[2] / CELL), round(CROP[3] / CELL)
        cx = (np.arange(self.nx) + 0.5) * CELL
        cy = (np.arange(self.ny) + 0.5) * CELL
        self.px, self.py = np.meshgrid(cx, cy, indexing="ij")
        self.buildings = data["buildings"]
        self.owner = np.full((self.nx, self.ny), -1, dtype=int)
        top = np.full((self.nx, self.ny), -1.0)
        for k, b in enumerate(self.buildings):
            m = _inside(self.px, self.py, self.frame.xy(b["footprint"])) & (b["height_m"] > top)
            self.owner[m], top[m] = k, b["height_m"]
        self._close_gaps()
        self._straighten()
        self.road = self._carriageways(data["roads"])
        self.plaza = np.zeros_like(self.road)
        for sq in data["squares"]:
            self.plaza |= _inside(self.px, self.py, self.frame.xy(sq["points"]))
        self.plaza &= (self.owner < 0) & ~self.road

    def _close_gaps(self) -> None:
        """Open cells no street reaches (the largest open area is the street), and gaps between buildings narrower
        than MIN_GAP_M, join the building beside them."""
        for _ in range(3):
            open_ = self.owner < 0
            label = _components(open_)
            main = np.bincount(label[open_]).argmax()
            fill = open_ & (label != main)
            n = round(MIN_GAP_M / CELL)
            for axis in (0, 1):
                o = np.moveaxis(self.owner, axis, 0)
                f = np.moveaxis(fill, axis, 0)
                for j in range(o.shape[1]):
                    for a, b in _runs(o[:, j] < 0):
                        if b - a < n and a > 0 and b < o.shape[0]:
                            f[a:b, j] = True
            if not fill.any():
                return
            for i, j in zip(*np.nonzero(fill)):
                near = [self.owner[a, b] for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                        if 0 <= a < self.nx and 0 <= b < self.ny and self.owner[a, b] >= 0]
                if near:
                    self.owner[i, j] = max(near, key=lambda k: self.buildings[k]["height_m"])

    def _straighten(self) -> None:
        """A front a cell out of line with a front at least twice as long that it continues, and at most JOG_M long, is
        moved onto that front's line, one at a time until none is left: a footprint a fraction of a degree off the
        grid, or a rounded corner, drawn in cells, steps by a cell along a front. A staircase of equal steps (a corner
        cut at an angle) stays."""
        while True:
            fronts = [r for r in self.boundaries() if r["kind"] == "front"]
            move = next(((r, n) for r in fronts for n in fronts
                         if (n["axis"], n["building"], n["open"]) == (r["axis"], r["building"], r["open"])
                         and abs(n["at"] - r["at"]) == CELL and (n["lo"] == r["hi"] or n["hi"] == r["lo"])
                         and r["hi"] - r["lo"] <= JOG_M and 2 * (r["hi"] - r["lo"]) <= n["hi"] - n["lo"]), None)
            if move is None:
                return
            r, n = move
            a0, a1 = round(r["lo"] / CELL), round(r["hi"] / CELL)
            c = round(min(r["at"], n["at"]) / CELL)  # the row of cells between the two lines
            cells = (slice(c, c + 1), slice(a0, a1)) if r["axis"] == 0 else (slice(a0, a1), slice(c, c + 1))
            strip = self.owner[cells]
            strip[strip == r["building"]] = -3  # marked, so a cell given below is not taken back
            strip[strip == OPEN] = r["building"]
            strip[strip == -3] = OPEN

    def _carriageways(self, roads: list[dict]) -> np.ndarray:
        """Each street's carriageway, a rectangle (`self.streets`, by name): along the street's axis from the crop's
        edge to its last point inside it, across centred on its centre line (the mean of its segments that run along
        the axis, by their length in the crop), as wide as the data says, and narrowed to leave SIDEWALK_M against the
        fronts on either side. A street whose segments bend (Fifth Street's into Vine) keeps its straight part."""
        built = self.owner >= 0
        size = (CROP[2], CROP[3])
        by_name: dict[str, list] = {}
        for r in roads:
            by_name.setdefault(r["name"], []).append(r)
        self.streets: dict[str, tuple] = {}
        out = np.zeros_like(built)
        for name, parts in sorted(by_name.items()):
            segs = [(p, q) for r in parts for p, q in zip(self.frame.xy(r["points"]), self.frame.xy(r["points"])[1:])]
            run = np.array([q - p for p, q in segs])
            k = int(np.abs(run).sum(axis=0).argmax())  # 0: along x, 1: along y
            weight, centre, ends = 0.0, 0.0, []
            for p, q in segs:
                d = q - p
                if abs(d[1 - k]) > math.tan(math.radians(10)) * abs(d[k]):
                    continue  # a bend
                a, b = sorted((p[k], q[k]))
                inside = max(0.0, min(b, size[k]) - max(a, 0.0))
                weight += inside
                centre += inside * (p[1 - k] + q[1 - k]) / 2
                if inside > 0:
                    ends += [min(max(a, 0.0), size[k]), min(max(b, 0.0), size[k])]
            if weight == 0:
                continue
            centre /= weight
            lo, hi = min(ends), max(ends)
            along, across = (self.px, self.py) if k == 0 else (self.py, self.px)
            span = (along >= lo) & (along <= hi)
            near = float(across[span & built & (across < centre)].max(initial=-math.inf)) + CELL / 2
            far = float(across[span & built & (across > centre)].min(initial=math.inf)) - CELL / 2
            half = max(r["width_m"] for r in parts) / 2
            low = CELL * math.ceil(max(centre - half, near + SIDEWALK_M) / CELL)
            high = CELL * math.floor(min(centre + half, far - SIDEWALK_M) / CELL)
            if high - low < 6.0:
                raise ValueError(f"{name}: {high - low:.1f} m of carriageway between its fronts")
            self.streets[name] = (k, float(lo), float(hi), low, high)
        # a street that ends inside the crop (at a bend) runs on to the middle of the street it meets
        for name, (k, lo, hi, low, high) in list(self.streets.items()):
            meets = [(o_low + o_high) / 2 for o, (ok, _, _, o_low, o_high) in self.streets.items() if ok != k]
            if lo > 0 and meets:
                lo = min(meets, key=lambda m: abs(m - lo))
            if hi < size[k] and meets:
                hi = min(meets, key=lambda m: abs(m - hi))
            self.streets[name] = (k, lo, hi, low, high)
        for k, lo, hi, low, high in self.streets.values():
            along, across = (self.px, self.py) if k == 0 else (self.py, self.px)
            out |= (along >= lo) & (along <= hi) & (across >= low) & (across <= high)
        return out & ~built

    def boundaries(self) -> list[dict]:
        """Every line where a cell's side changes, as runs along x or y of unit edges with the same two sides:
        {axis (0: a line x = at, 1: y = at), at, lo, hi, kind, building, open}. `kind` is a front (a building and the
        street), a party wall (a building and a lower one), a cut face (a building at the crop's edge) or a hoarding
        (the street at the crop's edge); `building` is the building whose wall it is; `open` the side, -1 or +1 across
        the line, that the street, the lower building or the crop's outside is on."""
        out = []
        pad = np.full((self.nx + 2, self.ny + 2), OUT, dtype=int)
        pad[1:-1, 1:-1] = self.owner
        for axis in (0, 1):
            a, b = (pad[:-1, 1:-1], pad[1:, 1:-1]) if axis == 0 else (pad[1:-1, :-1].T, pad[1:-1, 1:].T)
            for line in range(a.shape[0]):
                keys = [self._side(int(p), int(q)) for p, q in zip(a[line], b[line])]
                t = 0
                while t < len(keys):
                    t1 = t + 1
                    while t1 < len(keys) and keys[t1] == keys[t]:
                        t1 += 1
                    if keys[t] is not None:
                        kind, building, side = keys[t]
                        out.append({"axis": axis, "at": line * CELL, "lo": t * CELL, "hi": t1 * CELL, "kind": kind,
                                    "building": building, "open": side})
                    t = t1
        return out

    def _side(self, a: int, b: int):
        """The line between cell `a` and the next cell `b` along the axis: (kind, building, open side) or None."""
        if a == b:
            return None
        if OUT in (a, b):
            inner, side = (b, -1) if a == OUT else (a, 1)
            return ("hoarding", None, side) if inner == OPEN else ("cut", inner, side)
        if OPEN in (a, b):
            return ("front", b, -1) if a == OPEN else ("front", a, 1)
        ha, hb = self.buildings[a]["height_m"], self.buildings[b]["height_m"]
        if ha == hb:
            return None
        return ("party", a, 1) if ha > hb else ("party", b, -1)


# ---------------------------------------------------------------------------------------------- the layout
# Each building's look, by its id in the data: its wall, its doors' leaf and its window frames. A building in the crop
# with none is refused, so a new crop names its own.
LOOKS = {
    "carew-tower": {"wall": "red_bricks_04", "door": "rgb:0.42,0.3,0.1", "frame": "rgb:0.78,0.74,0.64"},
    "osm-42758451": {"wall": "painted_plaster_wall", "door": "rgb:0.1,0.1,0.11", "frame": "rgb:0.3,0.3,0.32"},
    "osm-46128564": {"wall": "concrete_block_wall", "door": "rgb:0.1,0.1,0.11", "frame": "rgb:0.3,0.3,0.32"},
}
# The front doors, each closed: (building, the front's axis (0: a line x = face, 1: y = face), the face, where along
# it). Every other bay of a front's ground floor is a shop window.
DOORS = {
    "carew_door": ("carew-tower", 0, 28.0, 25.0),           # on Vine
    "carew_door_n": ("carew-tower", 1, 35.5, 14.0),         # on West Fifth
    "foundry_door": ("osm-42758451", 1, 56.5, 15.0),        # on West Fifth
    "foundry_door_e": ("osm-42758451", 0, 29.5, 74.0),      # on Vine
    "westin_door": ("osm-46128564", 1, 12.5, 70.0),         # on East Fifth
    "westin_door_w": ("osm-46128564", 0, 47.0, 6.0),        # on Vine
}
WALL_T = 0.3
BAY_M = 4.0  # the fronts' window bays
SHOP = (2.8, 0.45, 2.9)  # a ground-floor window: width, sill, top
DOOR = (1.8, 2.6)  # a front door: width, height
STOREY_M, FIRST_M = 3.5, 4.0  # upper storeys: their height, and where the first starts
UPPER = (1.6, 0.9, 2.5)  # an upper window: width, sill and top above its storey's floor
UPPER_PROUD_M = 0.03  # how far an upper pane stands off its wall
ROOF = "rgb:0.3,0.3,0.32"
KERB = "rgb:0.62,0.62,0.6"
PAINT = "rgb:0.88,0.88,0.85"
PAVING, PLAZA = "concrete_pavement", "concrete_floor_worn_001"
GRANITE, BRONZE = "rgb:0.55,0.53,0.5", "rgb:0.3,0.22,0.12"


def _r(v: float) -> float:
    return round(float(v), 3)


def _rect_floors(mask: np.ndarray, material: str, z: float | None = None) -> list[list]:
    return [[_r(i0 * CELL), _r(j0 * CELL), _r(i1 * CELL), _r(j1 * CELL), material, *([z] if z else [])]
            for i0, j0, i1, j1 in rectangles(mask)]


def _bays(lo: float, hi: float) -> list[float]:
    """The centres of a front's window bays, BAY_M apart and centred on it, none closer than 0.8 m to its ends."""
    n = int((hi - lo - 1.6) // BAY_M)
    first = lo + (hi - lo - n * BAY_M) / 2 + BAY_M / 2
    return [first + k * BAY_M for k in range(n)]


def buildings(grid: Grid) -> dict:
    """The blocks: wall lines (fronts, party walls, cut faces) in a style per building, hoardings at the crop's edge
    where the street runs on, each front's doors and windows, the panes of its upper storeys, and a roof slab over each
    building's cells."""
    styles = {"hoarding": {"height": 2.0, "thickness": 0.06, "wall": "corrugated_iron", "frame": "corrugated_iron",
                           "posts": 2.5}}
    walls, doors, windows, roofs, panes, fronts = [], {}, [], [], [], []
    for k, b in enumerate(grid.buildings):
        if not (grid.owner == k).any():
            continue
        if b["id"] not in LOOKS:
            raise ValueError(f"{b['id']} ({b['name']}) is in the crop and has no look in LOOKS")
        styles[b["id"]] = {"height": _r(b["height_m"]), "thickness": WALL_T, "extend": False, "glass": "glass_dark",
                           **LOOKS[b["id"]]}
        for i0, j0, i1, j1 in rectangles(grid.owner == k):
            roofs.append({"kind": "block", "rect": [_r(i0 * CELL), _r(j0 * CELL), _r(i1 * CELL), _r(j1 * CELL)],
                          "z": [_r(b["height_m"] - 0.3), _r(b["height_m"])], "material": ROOF})
    for r in grid.boundaries():
        style = "hoarding" if r["kind"] == "hoarding" else grid.buildings[r["building"]]["id"]
        # a building's wall stands inside its own cells, its face on the line; a hoarding on the crop's edge
        at = r["at"] if r["kind"] == "hoarding" else r["at"] - r["open"] * WALL_T / 2
        line = [r["lo"], at, r["hi"], at] if r["axis"] == 1 else [at, r["lo"], at, r["hi"]]
        walls.append([*map(_r, line), style])
        if r["kind"] == "front":
            fronts.append((r, at))
    placed = set()
    for r, at in fronts:
        b = grid.buildings[r["building"]]
        mine = {name: along for name, (bid, axis, face, along) in DOORS.items()
                if (bid, axis, face) == (b["id"], r["axis"], r["at"]) and r["lo"] < along < r["hi"]}
        for name, along in mine.items():
            doors[name] = [*((_r(along), _r(at)) if r["axis"] == 1 else (_r(at), _r(along))), DOOR[0], "closed",
                           DOOR[1]]
            placed.add(name)
        for c in _bays(r["lo"], r["hi"]):
            xy = (_r(c), _r(at)) if r["axis"] == 1 else (_r(at), _r(c))
            if all(abs(c - along) > (SHOP[0] + DOOR[0]) / 2 + 0.3 for along in mine.values()):
                windows.append([*xy, SHOP[0], SHOP[1], SHOP[2]])
            # the storeys above: a pane on the wall's face (a layout cuts one window per stretch of wall)
            face, proud = r["at"], r["at"] + r["open"] * UPPER_PROUD_M
            across = [_r(min(face, proud)), _r(max(face, proud))]
            along = [_r(c - UPPER[0] / 2), _r(c + UPPER[0] / 2)]
            z = FIRST_M
            while z + UPPER[2] <= b["height_m"] - 1.0:
                rect = [along[0], across[0], along[1], across[1]] if r["axis"] == 1 else \
                    [across[0], along[0], across[1], along[1]]
                panes.append({"kind": "block", "rect": rect, "z": [_r(z + UPPER[1]), _r(z + UPPER[2])],
                              "material": "glass_dark"})
                z += STOREY_M
    if placed != set(DOORS):
        raise ValueError(f"doors on no front: {sorted(set(DOORS) - placed)}")
    return {"wall_styles": styles, "walls": walls, "doors": doors, "windows": windows, "fixtures": panes + roofs}


# The zebra crossings, by the street they cross and where along it their 3 m of stripes start (world metres, read off
# the made carriageways: each a little way out of the junction of Vine and Fifth).
CROSSINGS = {"crossing_vine_n": ("Vine Street", 53.5), "crossing_vine_s": ("Vine Street", 16.5),
             "crossing_e5th": ("East 5th Street", 44.5), "crossing_w5th": ("West 5th Street", 29.5)}


def crossing_box(grid: Grid, name: str) -> tuple[float, float, float, float]:
    street, start = CROSSINGS[name]
    k, _, _, low, high = grid.streets[street]
    return (start, low, start + 3.0, high) if k == 0 else (low, start, high, start + 3.0)


def streets(grid: Grid) -> list[list]:
    """The floors over the asphalt ground: paving, the plaza's own, kerbstones along the carriageways, the zebra
    crossings and the dashed centre lines."""
    paved = (grid.owner == OPEN) & ~grid.road
    floors = _rect_floors(paved & ~grid.plaza, PAVING) + _rect_floors(grid.plaza, PLAZA)
    # kerbstones: 0.2 m of the paving along every edge of a carriageway
    road = np.pad(grid.road, 1)
    for axis, side in ((0, 1), (0, -1), (1, 1), (1, -1)):  # the carriageway beyond the cell's +x, -x, +y or -y side
        shifted = road[1 + side:road.shape[0] - 1 + side, 1:-1] if axis == 0 else \
            road[1:-1, 1 + side:road.shape[1] - 1 + side]
        for i0, j0, i1, j1 in rectangles(paved & shifted):
            x0, y0, x1, y1 = i0 * CELL, j0 * CELL, i1 * CELL, j1 * CELL
            if axis == 0:
                x0, x1 = (x1 - 0.2, x1) if side > 0 else (x0, x0 + 0.2)
            else:
                y0, y1 = (y1 - 0.2, y1) if side > 0 else (y0, y0 + 0.2)
            floors.append([_r(x0), _r(y0), _r(x1), _r(y1), KERB, 0.002])
    keep_out: dict[str, list] = {name: [] for name in grid.streets}
    for name in CROSSINGS:
        street = CROSSINGS[name][0]
        x0, y0, x1, y1 = crossing_box(grid, name)
        k = grid.streets[street][0]
        keep_out[street].append((x0, x1) if k == 0 else (y0, y1))
        for s in np.arange((y0 if k == 0 else x0) + 0.5, (y1 if k == 0 else x1) - 0.4, 1.0):
            floors.append([_r(x0), _r(s), _r(x1), _r(s + 0.5), PAINT, 0.003] if k == 0 else
                          [_r(s), _r(y0), _r(s + 0.5), _r(y1), PAINT, 0.003])
    for name, (k, lo, hi, low, high) in grid.streets.items():
        for other, (ok, _, _, olow, ohigh) in grid.streets.items():
            if ok != k:  # no centre line through a junction
                keep_out[name].append((olow - 1.0, ohigh + 1.0))
        c = (low + high) / 2
        for a in np.arange(lo + 1.5, hi - 3.0, 6.0):
            if any(a < b1 + 1.0 and a + 3.0 > b0 - 1.0 for b0, b1 in keep_out[name]):
                continue
            floors.append([_r(a), _r(c - 0.06), _r(a + 3.0), _r(c + 0.06), PAINT, 0.003] if k == 0 else
                          [_r(c - 0.06), _r(a), _r(c + 0.06), _r(a + 3.0), PAINT, 0.003])
    return floors


# ---------------------------------------------------------------------------------------------- the places
# Everything below is RTB's, in world metres (x along Fifth Street, east; y along Vine Street, north), read off the
# made blocks and streets: Carew Tower x 0-28, y 0-35.5; The Foundry x 0-29.5, y 56.5-90; The Westin x 47-120,
# y 0-12.5; Vine's carriageway x 33-44; West Fifth's y 38.5-53 (x 0-38.5); East Fifth's y 20-37.5 (x 38.5-120).
# Rooms, in this order (a point on a shared edge is the first's): they cover the open ground and hold no building.
ROOMS = {
    "vine_south": [28, 0, 47, 20],          # Vine between the Carew Tower and The Westin, south of Fifth
    "west_fifth": [0, 35.5, 28, 56.5],      # West Fifth between the Carew Tower and The Foundry
    "junction": [28, 20, 44, 56.5],         # Vine through its junctions with the two halves of Fifth
    "vine_north": [29.5, 56.5, 44, 90],     # Vine north of Fifth, along The Foundry
    "east_fifth": [44, 12.5, 120, 37.5],    # East Fifth along The Westin
    "square": [44, 37.5, 120, 90],          # Fountain Square, north of East Fifth
}
SPOTS = {
    # the sidewalks: the Carew Tower's two, The Foundry's two, The Westin's two, and the square's edge
    "carew_w": [2.0, 37.0], "carew_n": [20.0, 37.0], "carew_corner": [31.0, 37.0], "carew_door": [30.5, 25.0],
    "vine_w_5th": [30.5, 18.0], "carew_s": [30.5, 2.0],
    "foundry_w": [2.0, 54.75], "foundry_corner": [31.0, 55.0], "foundry_e": [31.25, 72.0], "vine_w_n": [31.25, 88.0],
    "westin_corner": [46.0, 18.0], "vine_e_s": [45.5, 2.0], "westin_mid": [70.0, 16.25], "westin_e": [117.5, 16.25],
    "fifth_n_w": [46.0, 39.5], "fifth_n_e": [117.5, 39.5], "square_vine": [46.0, 55.0],
    # the square: round its edge, and the fountain's four sides
    "square_sw": [50.0, 44.0], "square_s": [76.0, 44.0], "square_se": [113.0, 44.0], "square_w": [50.0, 70.0],
    "square_e": [113.0, 70.0], "square_nw": [50.0, 87.0], "square_n": [76.0, 87.0], "square_ne": [113.0, 87.0],
    "fountain_s": [76.0, 62.5], "fountain_n": [76.0, 77.5], "fountain_w": [68.5, 70.0], "fountain_e": [83.5, 70.0],
    # the drone race (about 100 m): two starts side by side at Vine's south end, over the carriageway, north to Fifth,
    # round the corner and east along East Fifth to its end. It keeps to one lane of each street, clear of the painted
    # centre lines, which are plain to the flow deck (rtb/robots/crazyflie/sensing.py), and `air_a`'s line runs between
    # the stripes of the two zebras it crosses; `air_b`'s crosses a stripe of one.
    "air_a": [36.25, 3.0], "air_b": [37.75, 3.0], "air_vine": [36.25, 13.0], "air_corner": [36.25, 25.25],
    "air_fifth": [60.0, 25.25], "air_end": [115.5, 25.25],
    # the ground race (about 48 m, round one corner and across no road): two starts side by side at West Fifth's west
    # end, on the Carew Tower's sidewalk, east to the corner and south along its front on Vine, past its door, to the
    # crossing south of Fifth (`ground_goal`)
    "ground_a": [2.0, 36.4], "ground_b": [2.0, 37.6],
    # the hunt (B5): two starts at the arena's far corners, and six places a supply pad may stand at street level, in
    # pairs about the arena's middle (85, 60), so each of a pair is as far from one start as the other from the other
    "hunt_a": [58.0, 42.0], "hunt_b": [112.0, 78.0],
    "pad_1": [68.0, 48.0], "pad_2": [102.0, 72.0], "pad_3": [60.0, 66.0], "pad_4": [110.0, 54.0],
    "pad_5": [85.0, 42.0], "pad_6": [85.0, 78.0],
    # asphalt carriageway centre lines (Vine St x=38.5, East Fifth St y=28.75, West Fifth St y=46.0) for street traffic
    "road_vine_s": [38.5, 6.0], "road_e5_jct": [38.5, 28.75], "road_w5_jct": [38.5, 46.0],
    "road_vine_n": [38.5, 84.0], "road_w5_w": [7.0, 46.0], "road_e5_mid": [76.0, 28.75], "road_e5_e": [112.0, 28.75],
}
EDGES = [
    ["carew_w", "carew_n"], ["carew_n", "carew_corner"], ["carew_corner", "carew_door"], ["carew_door", "vine_w_5th"],
    ["vine_w_5th", "carew_s"], ["ground_a", "carew_w"], ["ground_b", "carew_w"],
    ["carew_corner", "foundry_corner"],                     # across West Fifth, at its crossing
    ["foundry_w", "foundry_corner"], ["foundry_corner", "foundry_e"], ["foundry_e", "vine_w_n"],
    ["foundry_corner", "square_vine"],                      # across Vine, north of Fifth
    ["vine_w_5th", "westin_corner"],                        # across Vine, south of Fifth
    ["vine_e_s", "westin_corner"], ["westin_corner", "westin_mid"], ["westin_mid", "westin_e"],
    ["westin_corner", "fifth_n_w"],                         # across East Fifth
    ["fifth_n_w", "square_sw"], ["square_vine", "square_sw"], ["square_vine", "square_w"],
    ["square_sw", "square_s"], ["square_s", "square_se"], ["square_se", "fifth_n_e"], ["square_se", "square_e"],
    ["square_e", "square_ne"], ["square_ne", "square_n"], ["square_n", "square_nw"], ["square_nw", "square_w"],
    ["square_s", "fountain_s"], ["square_n", "fountain_n"], ["square_w", "fountain_w"], ["square_e", "fountain_e"],
    # the drone race's course, joined to the sidewalks at its start only, so no walk is shorter over the road
    ["carew_s", "air_a"], ["air_a", "air_b"], ["air_a", "air_vine"], ["air_vine", "air_corner"],
    ["air_b", "air_corner"], ["air_corner", "air_fifth"], ["air_fifth", "air_end"],
    ["hunt_a", "square_sw"], ["hunt_b", "square_ne"],
    ["pad_1", "square_sw"], ["pad_2", "square_e"], ["pad_3", "square_w"], ["pad_4", "square_e"], ["pad_5", "square_s"],
    ["pad_6", "fountain_n"],
    # street traffic carriageway network (connected once at air_a so sidewalk walks never detour onto the road)
    ["air_a", "road_vine_s"], ["road_vine_s", "road_e5_jct"], ["road_e5_jct", "road_w5_jct"],
    ["road_w5_jct", "road_vine_n"], ["road_w5_jct", "road_w5_w"],
    ["road_e5_jct", "road_e5_mid"], ["road_e5_mid", "road_e5_e"],
]
REGIONS = {
    "carew_door": [28.2, 23.0, 32.8, 27.0],     # the paving before the Carew Tower's door on Vine
    "ground_goal": [28.2, 15.5, 32.8, 20.0],    # the ground race's goal: the sidewalk at Vine's crossing south of Fifth
    # cv-race's goal: the Carew Tower's sidewalk on West Fifth, its whole width, from 14.5 m east of `carew_w` past
    # `carew_n`: one straight block, so two lanes side by side are each 14.5 m to it
    "ground_fifth": [16.5, 35.5, 21.5, 38.5],
    "air_goal": [112.0, 21.0, 119.5, 29.0],     # the drone race's goal: East Fifth's east end, over its south lane
    "air_turn": [56.0, 21.0, 64.0, 29.0],       # over East Fifth's south lane, 24 m past the corner
    "air_vine": [34.5, 11.0, 38.0, 15.0],       # over Vine's west lane, 10 m on from `air_a`
    # cv-race-air's goal: over Vine's west lane where East Fifth opens off it, level with the Carew Tower's door, 20 m on
    # from `air_a`; its middle across is 0.5 m east of `air_corner`, between the race's two lanes (cases/versus/)
    "air_junction": [34.5, 23.25, 39.0, 27.25],
    "hunt_arena": [55.0, 40.0, 115.0, 80.0],    # the hunt's 60 x 40 m, the square and East Fifth's north sidewalk
    "fountain": [70.0, 64.0, 82.0, 76.0],       # the fountain and the paving round it
}
FOUNTAIN = (76.0, 70.0)
# [asset, x, y, z, yaw]: yaw 0 faces -y; a lamp faces the road it lights, a parked car lies along its kerb
ITEMS = [
    ["street_lamp_01", 32.5, 6.0, 0, 90], ["street_lamp_01", 12.0, 38.0, 0, 180], ["street_lamp_01", 16.0, 54.0, 0, 0],
    ["street_lamp_01", 32.5, 70.0, 0, 90], ["street_lamp_01", 44.5, 8.0, 0, -90], ["street_lamp_01", 62.0, 19.5, 0, 180],
    ["street_lamp_01", 98.0, 19.5, 0, 180], ["street_lamp_01", 66.0, 38.0, 0, 0], ["street_lamp_01", 100.0, 38.0, 0, 0],
    ["covered_car", 34.1, 9.0, 0, 0], ["covered_car", 42.9, 6.0, 0, 180], ["covered_car", 34.1, 76.0, 0, 0],
    ["covered_car", 42.9, 68.0, 0, 180], ["covered_car", 72.0, 21.1, 0, 90], ["covered_car", 106.0, 21.1, 0, 90],
    ["covered_car", 88.0, 36.4, 0, -90], ["covered_car", 14.0, 39.6, 0, 90],
    ["painted_wooden_bench", 70.0, 63.0, 0, 180], ["painted_wooden_bench", 82.0, 63.0, 0, 180],
    ["painted_wooden_bench", 70.0, 77.0, 0, 0], ["painted_wooden_bench", 82.0, 77.0, 0, 0],
    ["metal_trash_can", 64.5, 63.0, 0, 180], ["metal_trash_can", 87.5, 77.0, 0, 0],
    ["quiver_tree_01", 60.0, 56.0, 0.45, 20], ["quiver_tree_01", 92.0, 56.0, 0.45, 140],
    ["quiver_tree_01", 60.0, 80.0, 0.45, 260], ["quiver_tree_01", 92.0, 80.0, 0.45, 70],
]
SIGN_POLES = [(32.6, 38.1), (44.4, 19.7)]  # street names at the junction's corners


def furniture() -> tuple[list, list]:
    """The fixtures (the fountain, the trees' planters, the sign poles) and the signs."""
    fx, fy = FOUNTAIN
    fixtures = []
    for x0, y0, x1, y1 in ((-4, -4, 4, -3.6), (-4, 3.6, 4, 4), (-4, -3.6, -3.6, 3.6), (3.6, -3.6, 4, 3.6)):
        fixtures.append({"kind": "block", "rect": [fx + x0, fy + y0, fx + x1, fy + y1], "z": [0, 0.55],
                         "material": GRANITE})  # the basin's rim
    fixtures += [
        {"kind": "block", "rect": [fx - 3.6, fy - 3.6, fx + 3.6, fy + 3.6], "z": [0, 0.35], "material":
         "rgb:0.2,0.33,0.38"},  # the water
        {"kind": "block", "rect": [fx - 1.3, fy - 1.3, fx + 1.3, fy + 1.3], "z": [0.35, 2.2], "material": GRANITE},
        {"kind": "block", "rect": [fx - 0.6, fy - 0.6, fx + 0.6, fy + 0.6], "z": [2.2, 6.0], "material": BRONZE},
        {"kind": "block", "rect": [fx - 0.4, fy - 0.4, fx + 0.4, fy + 0.4], "z": [6.0, 7.8], "material": BRONZE}]
    for _, x, y, z, _ in (i for i in ITEMS if i[0] == "quiver_tree_01"):
        fixtures.append({"kind": "block", "rect": [x - 0.5, y - 0.5, x + 0.5, y + 0.5], "z": [0, z],
                         "material": "rgb:0.6,0.6,0.58"})
    for x, y in SIGN_POLES:
        fixtures.append({"kind": "block", "rect": [x - 0.04, y - 0.04, x + 0.04, y + 0.04], "z": [0, 3.3],
                         "material": "rgb:0.18,0.18,0.2"})
    green, white = "rgb:0.05,0.35,0.15", "rgb:1,1,1"
    (ax, ay), (bx, by) = SIGN_POLES
    signs = [
        [fx, fy - 1.32, 1.3, 0, 2.3, 0.4, "FOUNTAIN SQUARE", GRANITE, BRONZE],
        [28.2, 25.0, 3.4, 90, 4.0, 0.6, "CAREW TOWER", "rgb:0.2,0.15,0.08", "rgb:0.9,0.78,0.45"],
        [ax, ay, 3.0, 90, 0.9, 0.22, "VINE ST", green, white], [ax, ay, 3.0, -90, 0.9, 0.22, "VINE ST", green, white],
        [ax, ay, 2.7, 0, 0.9, 0.22, "W 5TH ST", green, white], [ax, ay, 2.7, 180, 0.9, 0.22, "W 5TH ST", green, white],
        [bx, by, 3.0, 90, 0.9, 0.22, "VINE ST", green, white], [bx, by, 3.0, -90, 0.9, 0.22, "VINE ST", green, white],
        [bx, by, 2.7, 0, 0.9, 0.22, "E 5TH ST", green, white], [bx, by, 2.7, 180, 0.9, 0.22, "E 5TH ST", green, white],
    ]
    return fixtures, signs


# ---------------------------------------------------------------------------------------------- the file
HEADER = """\
# The city: 120 x 90 m of Cincinnati's core around Fountain Square, under an open sky, made by rtb/blender/city.py
# from DroneRTS's OpenStreetMap data (worlds/city-source.json; map data (c) OpenStreetMap contributors, ODbL 1.0:
# NOTICE). Do not edit it by hand: change the script and run `uv run python -m rtb.blender.city`.
#
# x runs east along Fifth Street and y north along Vine Street: DroneRTS's plane turned {angle} degrees, the street
# grid's own angle, from {u0:g} m east and {v0:g} m north of its origin (39.1015 N, 84.512 W), in the grid's frame.
# The Carew Tower stands at the south-west, The Foundry at the north-west across West Fifth, The Westin along East
# Fifth's south side, and Fountain Square's plaza, with its fountain, north of East Fifth; Vine runs north-south
# between them. Buildings are blocks with fronts and no interiors. The kerbs are flush, as on the street, and
# hoardings close the crop where a street or the square runs on. People walk the sidewalks; the parked cars are static.
#
# Named for the versus cases: the drone race (`air_a`, `air_b` to `air_goal`, about 100 m over
# Vine and East Fifth's carriageways), the ground race (`ground_a`, `ground_b` to `ground_goal`, about 48 m round the
# Carew Tower's corner on its sidewalks), the hunt's arena (`hunt_arena`, 60 x 40 m), its starts (`hunt_a`, `hunt_b`)
# and the street-level places a supply pad may stand (`pad_1` to `pad_6`).
"""


class _Dumper(yaml.SafeDumper):
    """Lists of scalars, and short mappings of them, on one line, as the hand-written worlds have them."""


def _flow(value) -> bool:
    if isinstance(value, list):
        return all(isinstance(v, (int, float, str)) for v in value)
    return isinstance(value, dict) and all(isinstance(v, (int, float, str, list)) and _flow(v) or
                                           isinstance(v, (int, float, str)) for v in value.values())


_Dumper.add_representer(list, lambda d, v: d.represent_sequence("tag:yaml.org,2002:seq", v, flow_style=_flow(v)))
_Dumper.add_representer(dict, lambda d, v: d.represent_mapping("tag:yaml.org,2002:map", v.items(),
                                                               flow_style=_flow(v) and len(v) <= 8))


def make(data: dict) -> str:
    """The world's map file, from the reduced data."""
    grid = Grid(data)
    blocks = buildings(grid)
    fixtures, signs = furniture()
    regions = {name: {"min": [x0, y0], "max": [x1, y1]} for name, (x0, y0, x1, y1) in ROOMS.items()}
    regions.update({name: {"min": [x0, y0], "max": [x1, y1]} for name, (x0, y0, x1, y1) in REGIONS.items()})
    for name in CROSSINGS:
        x0, y0, x1, y1 = crossing_box(grid, name)
        regions[name] = {"min": [_r(x0), _r(y0)], "max": [_r(x1), _r(y1)]}
    layout = {
        "height": 20.0, "door_height": DOOR[1], "thickness": {"exterior": WALL_T, "interior": 0.1},
        "ceiling": False,
        "lid": 30.0,  # above the lower roofs, so a drone cannot climb out of the world; the Carew Tower stands through it
        "sky": "kloofendal_48d_partly_cloudy_puresky", "ground": {"texture": "clean_asphalt"},
        "wall_styles": blocks["wall_styles"], "rooms": ROOMS, "walls": {"exterior": blocks["walls"]},
        "doors": blocks["doors"], "windows": blocks["windows"], "floors": streets(grid), "signs": signs,
        "fixtures": fixtures + blocks["fixtures"], "items": ITEMS,
    }
    world = {"name": "city", "spots": SPOTS, "regions": regions, "edges": EDGES, "layout": layout}
    body = yaml.dump(world, Dumper=_Dumper, sort_keys=False, width=120, allow_unicode=True)
    return HEADER.format(angle=ANGLE_DEG, u0=CROP[0], v0=CROP[1]) + body


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rtb.blender.city", description=__doc__.split("\n\n")[0])
    p.add_argument("--reduce", action="store_true", help=f"fetch {SOURCE['path']} at {SOURCE['revision'][:12]} and "
                   f"write {REDUCED.relative_to(ROOT)} from it first")
    a = p.parse_args(argv)
    if a.reduce:
        REDUCED.write_text(json.dumps(reduce(), indent=1) + "\n", encoding="utf-8")
        print(REDUCED)
    WORLD.write_text(make(json.loads(REDUCED.read_text(encoding="utf-8"))), encoding="utf-8")
    print(WORLD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
