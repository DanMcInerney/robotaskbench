"""Photo/Desk, OSM Street, Floorplan & Heightmap Importers (Phase 5.4).

Zero Blender and zero external network calls:
- `import_desk_photo()`: converts either a real RGB desk photo PNG/JPG (via pure Pillow+NumPy color-blob
  segmentation) OR a structured desk layout JSON/YAML into a fitted `PlaceDefinition` + ready-to-prove
  tabletop sorting `Case` YAML!
- `import_osm_street()`: converts OpenStreetMap Overpass JSON (`nodes`, `highway` ways, `building` ways)
  into a drivable `PlaceDefinition` world YAML with roads, curbs, lane markings, buildings & derived nav graph!
- `import_floorplan()`: converts a grayscale floorplan image or room-polygon JSON/YAML into a `PlaceDefinition`!
- `import_heightmap()`: converts a grayscale elevation PNG image into a MuJoCo `mjGEOM_HFIELD` `PlaceDefinition`!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .layout_fit import LayoutItem, LayoutSpec, LayoutSurface, fit_scene_layout
from .placement import placement
from .schema import (
    HeightfieldSpec,
    LightSpec,
    PlaceDefinition,
    PolygonRoom,
    PropSpec,
    RoadSegment,
    SurfaceSpec,
    WallOpening,
    save_place_world,
)

# Canonical vivid colors detected in desk photos when segmenting directly from pixels
_COLOR_PROBES: tuple[tuple[str, tuple[float, float, float], str], ...] = (
    ("red_block", (0.85, 0.18, 0.16), "box"),
    ("green_tin", (0.18, 0.68, 0.30), "cylinder"),
    ("yellow_block", (0.90, 0.78, 0.15), "box"),
    ("blue_tray", (0.18, 0.44, 0.78), "tray"),
)


def _components(mask):
    """Keep disconnected objects of the same colour separate, ignoring isolated sensor noise."""
    h, w = mask.shape
    for row, col in zip(*np.nonzero(mask)):
        if not mask[row, col]:
            continue
        pending = [(row, col)]
        mask[row, col] = False
        points = []
        while pending:
            y, x = pending.pop()
            points.append((y, x))
            for a, b in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= a < h and 0 <= b < w and mask[a, b]:
                    mask[a, b] = False
                    pending.append((a, b))
        if len(points) >= 12:
            yield np.array(points).T


def _segment_desk_image(img_path: Path, desk_w: float, desk_d: float) -> dict[str, Any]:
    """Detect colored tabletop items + optional blue tray directly from a top-down RGB desk photo."""
    from PIL import Image, ImageOps

    with Image.open(img_path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB").resize((160, 120))
    arr = np.asarray(img, dtype=float) / 255.0  # (H, W, 3)
    H, W, _ = arr.shape
    items: list[dict[str, Any]] = []
    tray_rel: tuple[float, float] | None = None

    for name, ref_rgb, kind in _COLOR_PROBES:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        if name == "red_block":
            mask = (r > 0.55) & (r - np.maximum(g, b) > 0.25)
        elif name == "green_tin":
            mask = (g > 0.45) & (g - np.maximum(r, b) > 0.18)
        elif name == "yellow_block":
            mask = (r > 0.65) & (g > 0.55) & (b < 0.35)
        else:  # blue_tray
            mask = (b > 0.48) & (b - np.maximum(r, g) > 0.18)

        for number, (ys, xs) in enumerate(_components(mask), 1):
            width, height = np.ptp(xs) + 1, np.ptp(ys) + 1
            if (max(width, height) > 2 * min(width, height) or width > W / 2 or height > H / 2
                    or len(xs) < 0.45 * width * height):
                raise ValueError("Ambiguous or oblique desk image. Supply an overhead photo or reviewed item rel_xy.")
            dx = round((0.5 - float(ys.mean()) / H) * desk_w * 0.55, 3)
            dy = round((0.5 - float(xs.mean()) / W) * desk_d * 0.55, 3)
            if kind == "tray":
                if tray_rel is not None:
                    raise ValueError("Detected multiple possible trays. Supply the intended tray_rel_xy in a layout.")
                tray_rel = (dx, dy)
            else:
                items.append({
                    "name": name if number == 1 else f"{name}_{number}",
                    "shape": kind,
                    "color": list(ref_rgb),
                    "size": [0.042] * 3 if kind == "box" else [0.046, 0.046, 0.062],
                    "rel_xy": [dx, dy],
                })

    if not items:
        raise ValueError("No supported desk items detected. Use an overhead view with coloured items or a reviewed "
                         "layout with desk_size, items and tray_rel_xy.")
    return {
        "desk_size": [desk_w, desk_d, 0.04],
        "desk_height_m": 0.78,
        "tray_rel_xy": list(tray_rel) if tray_rel is not None else None,
        "items": items,
    }


def import_desk_photo(
    photo_or_spec: str | Path | dict[str, Any],
    out_dir: str | Path,
    *,
    name: str = "desk_sort",
    robot: str = "so101",
    desk_w: float = 0.90,
    desk_d: float = 0.72,
) -> dict[str, Any]:
    """Build a fitted tabletop sorting Place world + Case YAML from a desk photo PNG/JPG or layout dict/YAML.

    Returns `{world_yaml, case_yaml, place, fitted_items, case_dict}` ready for `rtb check`, `rtb see`,
    and `rtb prove` with zero Blender.
    """
    raw_out = Path(out_dir).resolve()
    if raw_out.suffix.lower() in (".yaml", ".yml"):
        # User passed a file path (`-o desk_world.yaml`): never create a directory named `desk_world.yaml/`!
        out = raw_out.parent
        out.mkdir(parents=True, exist_ok=True)
        world_target = raw_out
        case_target = raw_out.with_name(f"{raw_out.stem}_case.yaml")
    else:
        out = raw_out
        out.mkdir(parents=True, exist_ok=True)
        world_target = out / f"{name}_world.yaml"
        case_target = out / f"{name}_case.yaml"

    warnings = []
    if isinstance(photo_or_spec, dict):
        raw = dict(photo_or_spec)
    else:
        p = Path(photo_or_spec)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
            raw = _segment_desk_image(p, desk_w=desk_w, desk_d=desk_d)
            warnings.append("Colour detections only. Confirm overhead view, identities, shape, size and scale. "
                            "Supply measured desk_size and rel_xy in a layout for metric placement.")
        elif p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
        else:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))

    from ..core.abilities import STATION, setting_of
    from ..core.categories import can_attempt, declared

    if setting_of(robot) != STATION or not can_attempt("place", declared(robot)):
        raise ValueError(f"{robot}: desk sorting requires a fixed arm and gripper at a station")
    if not isinstance(raw, dict) or not raw.get("items"):
        raise ValueError("A desk layout requires at least one item and a destination")
    if not isinstance(raw["items"], list) or not all(isinstance(it, dict) for it in raw["items"]):
        raise ValueError("Describe each item with a name and rel_xy in a list")
    if Path(robot).is_dir() and (Path(robot) / "traits.yaml").is_file():
        robot = str(Path(robot).resolve())
    names = [it.get("name") for it in raw["items"]]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Give each desk item a distinct name")
    if raw.get("task") == "dinner":
        from .dinner import dinner_setting

        task = dinner_setting(out, robot, raw, world_name=world_target.name)
        case = {"id": f"{name}-setting", "engine": "mujoco", "world": f"./{world_target.name}",
                "seeds": {"dev": [0]}, **task}
        place = PlaceDefinition.model_validate(yaml.safe_load(world_target.read_text())["place"])
        mount = place.stations["mount"]
        if not task.get("reference"):
            warnings.append("Supply a manipulation policy for the selected arm.")
        return _write_desk(case_target, world_target, case, place, raw, {it["name"]: it for it in raw["items"]},
                           [*mount["mount"], mount["surface"]], warnings)
    if raw.get("task", "sort") != "sort":
        raise ValueError("Supported desk tasks are sort and dinner")
    has_tray = raw.get("tray_rel_xy") is not None
    if not has_tray:
        warnings.append("No destination tray. Add tray_rel_xy to the layout before running or registering this draft.")
    if not raw.get("desk_size"):
        warnings.append("Confirm the assumed desk_size in metres or supply measured dimensions.")
    dw, dd, dt = [float(x) for x in raw.get("desk_size", [desk_w, desk_d, 0.04])]
    dh = float(raw.get("desk_height_m", 0.78))
    desk_cx, desk_cy = 2.0, 2.0
    # Arm mounted near +x edge facing -x across the desk (matching RTB station convention)
    arm_mount = (round(desk_cx + dw * 0.34, 4), desk_cy, dh)
    tray_rel = tuple(float(x) for x in raw["tray_rel_xy"]) if has_tray else None
    if has_tray and (len(tray_rel) != 2 or abs(tray_rel[0]) + .09 > dw / 2 or abs(tray_rel[1]) + .09 > dd / 2):
        raise ValueError("tray_rel_xy must put the entire tray on the measured desk")
    tray_abs = (round(desk_cx + tray_rel[0], 4), round(desk_cy + tray_rel[1], 4), dh) if has_tray else None

    layout_items: list[LayoutItem] = []
    for it in raw.get("items") or []:
        rel = it.get("rel_xy")
        if not rel or len(rel) != 2:
            raise ValueError(f"Confirm rel_xy for {it['name']} in metres relative to the desk centre")
        layout_items.append(
            LayoutItem(
                name=str(it["name"]),
                size=tuple(float(x) for x in it.get("size", [0.042, 0.042, 0.042])),
                shape=str(it.get("shape", "box")),
                color=tuple(float(x) for x in it.get("color", [0.85, 0.2, 0.2])),
                mass=float(it.get("mass", 0.06)),
                on="desk",
                in_reach_of="arm_mount",
                min_reach_m=0.14,
                max_reach_m=0.33,
                clear_of=["arm_mount", "tray"] if has_tray else ["arm_mount"],
                hint_xy=(desk_cx + float(rel[0]), desk_cy + float(rel[1])),
            )
        )

    fitted = fit_scene_layout(
        LayoutSpec(
            surfaces=[LayoutSurface(name="desk", center=(desk_cx, desk_cy, dh), size_xy=(dw, dd), margin_m=0.06)],
            anchors={"arm_mount": arm_mount, **({"tray": tray_abs} if has_tray else {})},
            items=layout_items,
        )
    )

    spots = {f"spot_{key}": (*info["pos"][:2], dh) for key, info in fitted.items()}
    if has_tray:
        spots["desk_tray"] = tray_abs
    stations = {"arm_mount": {
        "say": "the desk", "robots": [robot], "mount": list(arm_mount[:2]), "yaw": 180.0, "surface": dh,
    }}

    place = PlaceDefinition(
        name=name,
        size=(4.0, 4.0),
        floor_material="wood_plank",
        outdoor=False,
        rooms=[
            PolygonRoom(
                name="studio_room",
                vertices=[(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)],
                height_m=2.7,
                wall_material="white_plaster",
                baseboard=True,
                openings=[WallOpening(edge_index=0, width_m=1.2, height_m=2.1, name="studio_door")],
            )
        ],
        surfaces=[
            SurfaceSpec(
                name="desk",
                pos=(desk_cx, desk_cy, dh),
                size=(dw, dd, dt),
                material="oak_wood",
                leg_material="dark_steel",
                tray_pos=tray_rel,
                tray_size=(0.18, 0.18),
            )
        ],
        props=[
            PropSpec(
                name="studio_led_bar",
                kind="box",
                pos=(desk_cx, desk_cy, 2.58),
                size=(1.1, 0.14, 0.03),
                color=(0.98, 0.99, 1.0, 1.0),
                material="led_panel",
                emission=0.55,
                visual_only=True,
            )
        ],
        lights=[
            LightSpec(
                name="desk_key",
                pos=(desk_cx + 0.3, desk_cy - 0.5, 2.52),
                dir=(-0.18, 0.22, -0.96),
                diffuse=(0.96, 0.94, 0.90),
                castshadow=True,
            )
        ],
        spots=spots,
        edges=[],
        stations=stations,
    )
    world_yaml = save_place_world(place, world_target)

    # Build a ready-to-run RTB Case sorting all detected items into `desk_tray`
    case_objects = []
    for item_name, info in fitted.items():
        sz = info["size"]
        shape = info["shape"]
        if shape == "cylinder":
            obj_size = [sz[0], sz[2]]  # (diameter, height) in RTB ObjectSpec
        else:
            obj_size = list(sz)
        case_objects.append({
            "name": item_name,
            "shape": shape,
            "size": obj_size,
            "mass": info["mass"],
            "colour": info["color"],
            "at": f"spot_{item_name}",
        })
    success = placement((key, "desk_tray") for key in fitted)
    case_dict: dict[str, Any] = {
        "id": f"{name}-sort",
        "engine": "mujoco",
        "world": f"./{world_yaml.name}",
        "say": f"Sort {', '.join(fitted)} into the desk tray.",
        "category": ["place"],
        "seeds": {"dev": [0]},
        "limit_s": 20.0,
        "robot": {"name": robot, "spawn": "arm_mount", "yaw": round(math.pi, 4)},
        "objects": case_objects,
        "success": success,
    }
    # A station controller depends on the kit's actual jaw geometry. Imported arms need their own policy.
    from ..kits import is_kit, kit_module

    if is_kit(robot) and hasattr(kit_module(robot).Kit, "JAWS") and len(fitted) == 1:
        case_dict["reference"] = {"kind": "station", "place": next(iter(fitted)), "tray": "desk_tray"}
    else:
        warnings.append("Provide a manipulation policy for this robot and item set.")
    if not has_tray:
        case_dict.pop("success")
        case_dict["draft"] = "missing tray_rel_xy"
    return _write_desk(case_target, world_yaml, case_dict, place, raw, fitted, arm_mount, warnings)


def _write_desk(case_target, world_yaml, case_dict, place, raw, fitted, arm_mount, warnings):
    case_target.write_text(yaml.safe_dump(case_dict, sort_keys=False), encoding="utf-8")

    bench_yaml = case_target.with_name(case_target.stem + "_bench.yaml")
    bench = {"name": case_dict["id"], "robots": [case_dict["robot"]["name"]], "trials": [{"case": f"./{case_target.name}", "seeds": [0]}]}
    bench_yaml.write_text(yaml.safe_dump(bench, sort_keys=False), encoding="utf-8")
    return {
        "ok": "draft" not in case_dict,
        "warnings": warnings,
        "layout": raw,
        "mount": list(arm_mount),
        "bench_yaml": bench_yaml,
        "world_yaml": world_yaml,
        "case_yaml": case_target,
        "place": place,
        "fitted_items": fitted,
        "tray_rel_xy": raw.get("tray_rel_xy"),
        "case_dict": case_dict,
    }


def import_osm_street(
    osm_source: str | Path | dict[str, Any],
    out_yaml: str | Path,
    *,
    name: str = "osm_street",
    default_road_width_m: float = 4.4,
    curb_height_m: float = 0.08,
) -> tuple[Path, PlaceDefinition]:
    """Import an OpenStreetMap Overpass JSON (`nodes` + `highway` & `building` `ways`) into a drivable Place YAML."""
    data = osm_source if isinstance(osm_source, dict) else json.loads(Path(osm_source).read_text(encoding="utf-8"))
    elements = data.get("elements") or []
    nodes: dict[int, tuple[float, float]] = {}
    for el in elements:
        if el.get("type") == "node":
            nodes[int(el["id"])] = (float(el["lat"]), float(el["lon"]))
    if not nodes:
        raise ValueError("OSM payload contains no nodes")

    lat0 = sum(v[0] for v in nodes.values()) / len(nodes)
    lon0 = sum(v[1] for v in nodes.values()) / len(nodes)
    m_per_lat = 111_132.0
    m_per_lon = 111_320.0 * math.cos(math.radians(lat0))

    raw_xy = {nid: ((lon - lon0) * m_per_lon, (lat - lat0) * m_per_lat) for nid, (lat, lon) in nodes.items()}
    min_x = min(p[0] for p in raw_xy.values()) - 6.0
    min_y = min(p[1] for p in raw_xy.values()) - 6.0
    xy = {nid: (round(p[0] - min_x, 3), round(p[1] - min_y, 3)) for nid, p in raw_xy.items()}
    max_x = max(p[0] for p in xy.values()) + 6.0
    max_y = max(p[1] for p in xy.values()) + 6.0

    roads: list[RoadSegment] = []
    props: list[PropSpec] = []
    road_i = 0
    bldg_i = 0
    for el in elements:
        if el.get("type") != "way":
            continue
        tags = el.get("tags") or {}
        pts = [xy[int(nid)] for nid in (el.get("nodes") or []) if int(nid) in xy]
        if len(pts) < 2:
            continue
        if "highway" in tags:
            rname = str(tags.get("name") or f"road_{road_i}").lower().replace(" ", "_")
            width = float(tags.get("width", default_road_width_m))
            roads.append(
                RoadSegment(
                    name=f"{rname}_{road_i}" if any(r.name == rname for r in roads) else rname,
                    points=pts,
                    width_m=width,
                    curb_height_m=curb_height_m,
                )
            )
            road_i += 1
        elif "building" in tags and len(pts) >= 3:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
            sx, sy = max(1.0, max(xs) - min(xs)), max(1.0, max(ys) - min(ys))
            h = float(tags.get("height", 6.0))
            facade_mats = ("brick", "white_stucco", "painted_plaster", "concrete_block")
            props.append(
                PropSpec(
                    name=f"building_{bldg_i}",
                    kind="box",
                    pos=(round(cx, 3), round(cy, 3), 0.0),
                    size=(round(sx, 3), round(sy, 3), h),
                    color=(0.74, 0.71, 0.67, 1.0),
                    material=facade_mats[bldg_i % len(facade_mats)],
                )
            )
            bldg_i += 1

    place = PlaceDefinition(
        name=name,
        size=(round(max(16.0, max_x), 2), round(max(16.0, max_y), 2)),
        floor_material="concrete_pavement",
        outdoor=True,
        roads=roads,
        props=props,
    )
    out = save_place_world(place, out_yaml)
    return out, place


def import_floorplan(
    src: str | Path | dict[str, Any],
    out_yaml: str | Path,
    *,
    name: str = "floorplan_world",
    meters_per_pixel: float = 0.05,
    wall_height_m: float = 2.6,
) -> tuple[Path, PlaceDefinition]:
    """Import a floorplan YAML/JSON (list of rooms) OR grayscale PNG wall mask into a `PlaceDefinition`."""
    if isinstance(src, dict):
        data = src
    else:
        p = Path(src)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
            from PIL import Image

            gray = np.asarray(Image.open(p).convert("L"), dtype=float)
            H, W = gray.shape
            w_m = round(W * meters_per_pixel, 2)
            h_m = round(H * meters_per_pixel, 2)
            # Extract dark-pixel wall blocks on a coarse grid
            cell = max(1, min(H, W) // 16)
            props: list[PropSpec] = []
            idx = 0
            for r in range(0, H, cell):
                for c in range(0, W, cell):
                    patch = gray[r : r + cell, c : c + cell]
                    if float((patch < 80).mean()) > 0.35:
                        cx = (c + 0.5 * patch.shape[1]) * meters_per_pixel
                        cy = (H - (r + 0.5 * patch.shape[0])) * meters_per_pixel
                        props.append(
                            PropSpec(
                                name=f"fp_wall_{idx}",
                                kind="box",
                                pos=(round(cx, 3), round(cy, 3), 0.0),
                                size=(round(patch.shape[1] * meters_per_pixel, 3), round(patch.shape[0] * meters_per_pixel, 3), wall_height_m),
                                color=(0.82, 0.82, 0.80, 1.0),
                            )
                        )
                        idx += 1
            place = PlaceDefinition(
                name=name,
                size=(max(4.0, w_m), max(4.0, h_m)),
                floor_material="wood_plank",
                outdoor=False,
                props=props,
                spots={"start": (round(w_m * 0.25, 2), round(h_m * 0.5, 2), 0.0), "goal": (round(w_m * 0.75, 2), round(h_m * 0.5, 2), 0.0)},
                edges=[("start", "goal")],
            )
            return save_place_world(place, out_yaml), place
        elif p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))

    rooms = [
        PolygonRoom.model_validate({**r, "baseboard": r.get("baseboard", True), "wall_material": r.get("wall_material", "white_plaster")})
        for r in (data.get("rooms") or [])
    ]
    xs = [v[0] for r in rooms for v in r.vertices] or [10.0]
    ys = [v[1] for r in rooms for v in r.vertices] or [10.0]
    place = PlaceDefinition(
        name=str(data.get("name") or name),
        size=(round(max(xs) + 2.0, 2), round(max(ys) + 2.0, 2)),
        floor_material="wood_plank",
        outdoor=False,
        rooms=rooms,
    )
    return save_place_world(place, out_yaml), place


def import_heightmap(
    png_path: str | Path,
    out_yaml: str | Path,
    *,
    name: str = "terrain_world",
    size_xy: tuple[float, float] = (16.0, 16.0),
    max_z: float = 0.8,
    grid_max: int = 48,
) -> tuple[Path, PlaceDefinition]:
    """Import a grayscale PNG elevation map into a MuJoCo `mjGEOM_HFIELD` `PlaceDefinition` world YAML."""
    from PIL import Image

    img = Image.open(png_path).convert("L")
    w, h = img.size
    scale = min(1.0, grid_max / max(w, h))
    if scale < 1.0:
        img = img.resize((max(4, int(w * scale)), max(4, int(h * scale))))
    arr = np.asarray(img, dtype=float) / 255.0
    heights = [[round(float(v), 4) for v in row] for row in arr]

    sx, sy = float(size_xy[0]), float(size_xy[1])
    place = PlaceDefinition(
        name=name,
        size=(sx, sy),
        floor=False,
        outdoor=True,
        heightfields=[
            HeightfieldSpec(
                name="terrain",
                pos=(sx * 0.5, sy * 0.5, 0.0),
                size_xy=(sx, sy),
                max_z=max_z,
                heights=heights,
                material="gravel",
            )
        ],
        spots={
            "start": (round(sx * 0.25, 2), round(sy * 0.5, 2), round(max_z + 0.15, 3)),
            "goal": (round(sx * 0.75, 2), round(sy * 0.5, 2), round(max_z + 0.15, 3)),
        },
        regions={
            "goal": {"min": [round(sx * 0.65, 2), round(sy * 0.35, 2)], "max": [round(sx * 0.85, 2), round(sy * 0.65, 2)]}
        },
        edges=[("start", "goal")],
    )
    return save_place_world(place, out_yaml), place
