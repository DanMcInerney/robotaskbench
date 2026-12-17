"""World builders. A world described by a layout (rtb/core/layout.py) is built by `layout_world`, which has
`build(case, world_map, seed) -> MjSpec`, the world's own geometry, and `overview(world_map) -> dict`, the numbers of
its overview camera; scene assembly (rtb/mujoco/scene.py) adds the region markers, the loose objects, the camera, the
movers and the robot."""

from __future__ import annotations

from ...core.case import Case
from ...core.world import WorldMap
from . import layout_world


def builder_for(case: Case, world: WorldMap):
    """The case's builder: `place` worlds compile via `rtb.places.compiler`; `layout` worlds use `layout_world`."""
    if "place" in world.extra:
        from ...places import compiler as place_world

        return place_world
    if "layout" not in world.extra:
        raise ValueError(f"no MuJoCo builder for world {case.world!r}: its map has no layout or place block")
    return layout_world
