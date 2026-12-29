"""`rtb see`: a picture of a world, a case or a chain before any trial, from outside or through the robot's camera."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..core import yamlfile
from ..core.case import Case
from ..core.case_arg import resolve_case
from ..core.world import REPO, WORLDS_DIR, WorldMap
from ..exits import Refused
from ..mujoco.plant import MujocoPlant
from ..mujoco.scene_probe import default_entity, evaluate_checks_at_current_state, teleport_robot
from ..mujoco.spectator import Spectator, clear_view, framing, orbit

# from the robot's heading, its elevation, and how many times the usual distance
ANGLES = {"overhead": (0.0, -68.0, 1.0), "iso": (-42.0, -32.0, 1.15), "front": (180.0, -28.0, 1.05),
          "side": (-90.0, -18.0, 1.1)}


def _case_of(source: str | Path | Case, robot: str | None) -> Case:
    """The case; for a world named alone, one to look round it with."""
    named = [] if isinstance(source, Case) else [Path(source), REPO / source, WORLDS_DIR / f"{source}.yaml"]
    file = next((path for path in named if path.is_file()), None)
    if file is None or not yamlfile.load(file).keys() & {"spots", "place"}:
        return resolve_case(source, robot=robot)
    world = WorldMap.load(file)
    return Case.model_validate({
        "id": f"preview-{world.name}", "engine": "mujoco", "world": str(source), "say": "Preview", "category": ["go"],
        "limit_s": 10.0, "seeds": {"dev": [0]},
        "robot": {"name": robot or "turtlebot3", "spawn": next(iter(world.spots))},
        "success": {"inside": {"entity": "robot", "region": next(iter(world.regions))}}})


def tiled(pictures: dict[str, Image.Image], width: int, height: int, *, columns: int) -> Image.Image:
    sheet = Image.new("RGB", (columns * width, -(-len(pictures) // columns) * height), (16, 20, 26))
    draw = ImageDraw.Draw(sheet)
    for i, (name, picture) in enumerate(pictures.items()):
        x, y = i % columns * width, i // columns * height
        tile = picture.convert("RGB")
        tile.thumbnail((width, height), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x + (width - tile.width) // 2, y + (height - tile.height) // 2))
        draw.rectangle([x + 6, y + 6, x + 14 + draw.textlength(name), y + 26], fill=(16, 20, 26))
        draw.text((x + 10, y + 10), name, fill=(242, 246, 250))
    return sheet


def _robot_picture(plant, entity: str, camera: str | None) -> np.ndarray:
    if (eye := plant.eyes.get(entity)) is None:
        raise ValueError(f"{entity} has no camera in this case")
    pictures = eye.look()
    if camera is not None and camera not in pictures:
        raise ValueError(f"{entity} has no camera {camera!r}; it has {', '.join(pictures)}")
    return pictures[camera or next(iter(pictures))]


def see(
    source: str | Path | Case,
    *,
    out_png: str | Path,
    seed: int = 0,
    robot: str | None = None,
    view: str = "overhead",
    width: int = 640,
    height: int = 480,
    azimuth: float | None = None,
    elevation: float | None = None,
    distance: float | None = None,
    lookat: tuple[float, float, float] | None = None,
    pose: tuple[float, ...] | None = None,
    entity: str | None = None,
    camera: str | None = None,
    eval_checks: bool = False,
) -> dict[str, Any]:
    """`view`: one of `ANGLES`, `camera` (the robot's own) or `sheet` (four on one). `pose`: (x, y, yaw_deg) or
    (x, y, z, yaw_deg), where the robot is put first. `eval_checks`: what the referee says of each check there."""
    case = _case_of(source, robot)
    if case.engine != "mujoco":
        raise Refused(f"{case.id} is on the {case.engine} engine, which has nothing to draw")
    if pose is not None and len(pose) not in (3, 4):
        raise ValueError("pose must have 3 values `(x, y, yaw_deg)` or 4 values `(x, y, z, yaw_deg)`")
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    said: dict[str, Any] = {}
    with closing(MujocoPlant(direct_dev=True)) as plant:
        plant.build(case, seed)
        me = default_entity(plant, entity)
        if pose is not None:
            x, y, *z, yaw = pose
            said |= {"pose": [round(float(v), 3) for v in pose],
                     "teleported": teleport_robot(plant, x, y, yaw, z=z[0] if z else None, entity=me)}
        focus, far, heading = framing(plant, case, entity)
        if said.get("teleported"):
            heading = yaw
        if eval_checks:
            said["checks"] = evaluate_checks_at_current_state(plant, case, plant.world, seed=seed)
        if lookat is not None:
            focus = np.asarray(lookat, dtype=float)

        def outside(view: str, w: int, h: int) -> np.ndarray:
            turn, tilt, times = ANGLES[view]
            at = heading + turn, tilt, far * times
            if view != "overhead" and azimuth is elevation is distance is None:  # nobody chose it: past no wall
                at = clear_view(plant, plant.adapters[me], focus + [0, 0, 0.25], *at)
            az, el, away = (own if given is None else given for given, own in zip((azimuth, elevation, distance), at))
            return spectator.look(orbit(focus, away, az, el), w, h)

        if view == "camera":
            rgb = _robot_picture(plant, me, camera)
        else:
            with closing(Spectator(plant)) as spectator:
                if view == "sheet":
                    w, h = width // 2, height // 2
                    tiles = {"Overhead": outside("overhead", w, h), "3/4 view": outside("iso", w, h),
                             "Side view": outside("side", w, h)}
                    tiles |= ({"Robot camera": _robot_picture(plant, me, camera)} if me in plant.eyes else
                              {"Front view": outside("front", w, h)})
                    pictures = {title: Image.fromarray(tile) for title, tile in tiles.items()}
                    rgb = np.asarray(tiled(pictures, w, h, columns=2))
                else:
                    rgb = outside(view, width, height)
        entities = {name: [round(float(x), 3) for x in at] for name, at in plant.truth().pos.items()}
    Image.fromarray(rgb).save(out, format="PNG")
    return {"ok": True, "path": str(out), "case": case.id, "world": case.world, "robot": case.robots[0].name,
            "seed": seed, "view": view, "width": rgb.shape[1], "height": rgb.shape[0], "entities": entities, **said}
