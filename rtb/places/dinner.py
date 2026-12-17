"""A reviewed place setting. Local X points away from the diner, local Y to the diner's left."""

from __future__ import annotations

import math
from pathlib import Path

from .placement import placement
from .schema import LightSpec, PlaceDefinition, PolygonRoom, PropSpec, SurfaceSpec, save_place_world

# Length, width and mass are model estimates in SI units.
_UTENSILS = {"fork": (.194, .025, .044), "knife": (.204, .022, .052), "spoon": (.188, .038, .046)}


def dinner_setting(out: Path, robot: str, layout: dict | None = None, *, world_name: str = "world.yaml") -> dict:
    """Make one simultaneous goal, independent of the order the example controller uses."""
    from ..core.abilities import STATION, setting_of
    from ..core.categories import can_attempt, declared

    if setting_of(robot) != STATION or not can_attempt("place", declared(robot)):
        raise ValueError(f"{robot}: setting a placemat requires a station arm with a gripper")
    if layout is None:
        layout = {"mat_size": [.34, .44], "items": [
            {"name": "fork", "rel_xy": [-.012, .067], "yaw": 6},
            {"name": "knife", "rel_xy": [.016, -.063], "yaw": -7},
            {"name": "spoon", "rel_xy": [-.022, 0], "yaw": 4},
        ]}
    items = layout.get("items") or []
    if len(items) != 3 or {it.get("name") for it in items} != set(_UTENSILS):
        raise ValueError("A dinner layout needs a fork, knife and spoon, each with rel_xy and yaw in degrees")
    depth, width = layout.get("mat_size") or (0, 0)
    if not (.28 <= depth <= .50 and .39 <= width <= .70):
        raise ValueError("Supply mat_size [depth, width] in metres that fits the setting and table")
    top = float(layout.get("desk_height_m", .76))
    z = top + .003
    mount = [2.37, 2.0]
    mat = tuple(layout.get("mat_color", [.11, .22, .29])) + (1.,)
    props = [PropSpec(name="placemat", kind="box", pos=(2, 2, top), size=(depth, width, .003),
                      color=mat, material="fabric_linen", corner_radius_m=.014, roughness=.95)]
    props.append(PropSpec(name="base_plate", pos=(*mount, top), size=(.15,.15,.014),
                          color=(.09,.09,.11,1), corner_radius_m=.009))
    if layout.get("saucer"):
        props.extend([
            PropSpec(name="saucer", kind="cylinder", pos=(2,2.02,z), size=(.128,.128,.008),
                     color=(.73,.74,.72,1), metallic=.7, roughness=.25),
            PropSpec(name="rim", kind="tube", points=[(2+.06*math.cos(i*math.pi/32),
                     2.02+.06*math.sin(i*math.pi/32), z+.009) for i in range(65)],
                     radius_m=.002, color=(.84,.84,.81,1), metallic=.8, visual_only=True),
        ])
    for n, offset in enumerate((.008, .011)):
        # Sewn double border just above the fabric, outside the contact model.
        a, b = depth / 2 - offset, width / 2 - offset
        points = [(2 + dx, 2 + dy, z) for dx, dy in ((a,b),(-a,b),(-a,-b),(a,-b),(a,b))]
        props.append(PropSpec(name=f"hem_{n}", kind="tube", points=points, radius_m=.00055,
                              color=(.78,.66,.43,1), visual_only=True))
    spots, regions, objects, angles, milestones = {}, {}, [], [], []
    targets = {"fork": .111, "spoon": -.166, "knife": -.104}
    for item in items:
        key = item["name"]
        length, span, mass = _UTENSILS[key]
        if "rel_xy" not in item or "yaw" not in item:
            raise ValueError(f"Confirm rel_xy and yaw for {key}")
        x, y = map(float, item["rel_xy"])
        yaw = float(item["yaw"])
        if not (abs(x) < depth / 2 and abs(y) < width / 2 and math.isfinite(yaw)):
            raise ValueError(f"Check {key} centre and yaw against mat_size")
        spots[f"start_{key}"] = (2 + x, 2 + y, z)
        objects.append(dict(name=key, shape="dinner_knife" if key == "knife" else key,
                            size=[length, span, .016], colour=[.78, .75, .69], mass=mass,
                            at=f"start_{key}", yaw=yaw))
        ty = 2 + targets[key]
        tx = 2 + length / 2 - .10
        region = f"set_{key}"
        regions[region] = {"min": [tx-.016, ty-.015, z+.003], "max": [tx+.016, ty+.015, z+.014]}
        checks = [{"aligned": {"entity": key, "yaw_deg": 0, "tol_deg": 9}},
                  {"upright": {"entity": key, "max_deg": 11}}]
        angles.extend(checks)
        milestones.append(dict(name=region, weight=1/3, latch=False,
                               check=placement([(key, region)], seconds=1.5, extra=checks)))
    scene = PlaceDefinition(
        name="dining_studio", size=(4, 4), lighting_preset="daylight_room", exposure=1.45, floor_material="wood_plank",
        rooms=[PolygonRoom(name="dining", vertices=[(0,0), (4,0), (4,4), (0,4)], height_m=2.8,
                           wall_material="white_plaster", baseboard=True)],
        surfaces=[SurfaceSpec(name="table", pos=(2, 2, top), size=(1.12, .81, .036), material="oak_wood",
                              leg_material="dark_steel")],
        props=props, spots=spots, regions=regions, edges=[],
        lights=[LightSpec(name="window", pos=(1.2, 2.7, 2.3), dir=(.5,-.45,-1),
                          diffuse=(.98,.96,.91), castshadow=True)],
        stations={"mount": {"say": "the dining table", "mount": mount, "yaw": 180, "surface": top+.014,
                            "robots": [robot]}},
    )
    save_place_world(scene, out / world_name)
    setting = {key: f"set_{key}" for key in targets}
    return dict(say="Set the placemat for dinner. Put the fork on the left, knife on the right and spoon outside "
                    "the knife, handles towards the diner opposite the arm. Release all three for 1.5 seconds.",
                robot=dict(name=robot, spawn="mount", yaw=math.pi), objects=objects, category=["place"], limit_s=65,
                success=placement(setting.items(), seconds=1.5, extra=angles), milestones=milestones,
                **({"reference": {"kind": "station", "setting": setting}} if robot == "b601" else {}))
