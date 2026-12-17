"""A world's layout joined to its prebuilt assets' measured shapes (project venv only; Blender gets plain JSON).

- `asset_shapes(id)`: worlds/assets/<id>.json, written by `rtb assets`: the model's bounding box in its normalised
  frame and its collision shapes.
- `layout_of(world)`: the map file's `layout:` block as a `Layout`.
- `resolved_placements(layout)`: every item with its height resolved ("on:<label>").
- `layout_hash(world)`: a fingerprint of the layout and the assets it uses, which names the built render scene.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

from .layout import Layout, placements
from .world import REPO, WorldMap

ASSETS_DIR = REPO / "worlds" / "assets"


@lru_cache(maxsize=None)
def asset_shapes(asset: str) -> dict:
    path = ASSETS_DIR / f"{asset}.json"
    if not path.exists():
        raise FileNotFoundError(f"no collision file for asset {asset!r} at {path}: run `python -m rtb assets`")
    return json.loads(path.read_text(encoding="utf-8"))


def layout_of(world: WorldMap) -> Layout:
    if "layout" not in world.extra:
        raise ValueError(f"world {world.name} has no layout block")
    return Layout.from_dict(world.extra["layout"])


def layout_assets(layout: Layout) -> list[str]:
    """Every asset a layout places: its items' and its per-seed things'."""
    return sorted({item[0] for item in layout.items} | {c["asset"] for c in layout.choices.values() if "asset" in c})


def resolved_placements(layout: Layout):
    ids = layout_assets(layout)
    bbox = {a: tuple(asset_shapes(a)["bbox"]) for a in ids}
    return placements(layout, bbox), bbox


def layout_hash(world: WorldMap, *extra: bytes) -> str:
    layout = layout_of(world)
    h = hashlib.sha256(json.dumps(world.extra["layout"], sort_keys=True).encode())
    for a in layout_assets(layout):
        h.update((ASSETS_DIR / f"{a}.json").read_bytes())
    for e in extra:
        h.update(e)
    return h.hexdigest()[:16]
