"""What covers a world's ground, for a wheel's grip and a laser's return. The physics has only the plane. From the
bottom up: the bare ground, the rooms' floors, the roads, then every thin thing lying flat (a rug, a mat, paint).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CELL_M = 0.04
THIN_M = 0.02  # a fixed box no higher than this lies on the ground


@dataclass(frozen=True)
class Covering:
    name: str
    material: str | None  # of materials.yaml; None: nobody named one
    colour: tuple[float, ...] | None = None


def covers(prop: dict) -> bool:
    """Whether a place's prop is a covering: drawn, thin and lying on the ground."""
    return bool(prop.get("visual_only") and prop.get("kind", "box") == "box" and "size" in prop
                and prop["pos"][2] + prop["size"][2] <= THIN_M)


class Ground:
    def __init__(self, place: dict | None):
        place = place or {}
        self.coverings = [Covering(str(place.get("name", "")), place.get("floor_material"), place.get("floor_color"))]
        wide, deep = place.get("size", (12.0, 10.0))
        self._cells = np.zeros((math.ceil(deep / CELL_M) + 1, math.ceil(wide / CELL_M) + 1), np.uint16)
        for room in place.get("rooms") or ():
            if room.get("floor_material") and float(room.get("floor_z", 0.0)) <= 0.01:
                self._lay(Covering(room["name"], room["floor_material"], room.get("floor_color")), room["vertices"])
        for p in place.get("props") or ():
            if covers(p):
                self._lay(Covering(p["name"], p.get("material"), p.get("color")),
                          _box(*p["pos"][:2], p["size"][0] / 2, p["size"][1] / 2, p.get("yaw", 0.0)))

    def _lay(self, covering: Covering, outline) -> None:
        x, y = np.array(outline, float).T
        rows, cols = (slice(max(0, int(v.min() / CELL_M)), max(0, int(v.max() / CELL_M) + 1)) for v in (y, x))
        cells = self._cells[rows, cols]
        px = (cols.start + np.arange(cells.shape[1]) + 0.5) * CELL_M
        py = ((rows.start + np.arange(cells.shape[0]) + 0.5) * CELL_M)[:, None]
        inside = np.zeros(cells.shape, bool)
        for x0, y0, x1, y1 in zip(x, y, np.roll(x, -1), np.roll(y, -1)):
            if y0 != y1:
                inside ^= ((y0 > py) != (y1 > py)) & (px < x0 + (py - y0) * (x1 - x0) / (y1 - y0))
        cells[inside] = len(self.coverings)
        self.coverings.append(covering)

    def at(self, x, y):
        """The index in `coverings` of what is on top at a point, or at each of many."""
        row, col = np.floor(np.asarray(y) / CELL_M).astype(int), np.floor(np.asarray(x) / CELL_M).astype(int)
        rows, cols = self._cells.shape
        known = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        return np.where(known, self._cells[np.clip(row, 0, rows - 1), np.clip(col, 0, cols - 1)], 0)


def _box(x: float, y: float, hx: float, hy: float, yaw: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * u - s * v, y + s * u + c * v) for u, v in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
