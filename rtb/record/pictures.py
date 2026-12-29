"""The pictures of each robot's own first camera, for a trial's page (watch.py): those drawn in the trial
(`eyes/<camera>/`), or for a trial that kept none those drawn afterwards (`<trial>.eyes/`, `rtb watch --eyes`). These
show what a camera on that robot would have seen where the record has everything: nobody saw them in the trial, and the
page says so. They need a GPU."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from urllib.parse import quote

from .. import record
from .inputs import case_of
from .poses import SCENE
from .reader import read_jsonl

INDEX = "index.jsonl"
FPS = 10  # of the pictures drawn afterwards


class NoPictures(ValueError):
    """A trial whose robots' views cannot be drawn afterwards, and why."""


def drawn(run: Path) -> Path:
    run = Path(run).resolve()
    return run.parent / f"{run.name}.eyes"


def camera(view) -> str:
    """A side's first camera: its kit's sheet's first, else `front`."""
    from ..robots import sheet_for

    sheet = sheet_for(view.robot.name)
    return sheet.cameras[0].name if sheet is not None and sheet.cameras else "front"


def folder(run: Path, view) -> tuple[Path, bool] | None:
    """Where a side's pictures are, and whether they were drawn in the trial."""
    name, entity = camera(view), view.robot.entity
    for found, in_run in ((record.eyes(run, entity) / name, True),
                          (record.side(drawn(run), entity) / name, False)):
        if (found / INDEX).is_file():
            return found, in_run
    return None


def undrawn(run: Path) -> list[str]:
    """The robots that had a camera in the trial and have no pictures."""
    from ..core.categories import has_camera

    return [view.robot.entity for view in case_of(run).sides()
            if has_camera(view) and folder(run, view) is None]


def undrawn_note(run: Path) -> str | None:
    robots = undrawn(run)
    if not robots:
        return None
    whose = "the robot's camera is" if robots == ["robot"] else (
        f"{robots[0]}'s camera is" if len(robots) == 1 else " and ".join(f"{e}'s" for e in robots) + " cameras are")
    return (f"note: {whose} not in it: the trial kept no pictures. `rtb watch {run} --eyes` draws "
            f"{'it' if len(robots) == 1 else 'them'} afterwards from the record")


def camera_folders(run: Path) -> list[Path]:
    """Each camera's folder of the trial's own pictures, a lone robot's or each side's."""
    return sorted(cam for eyes in (run / record.EYES, *run.glob(f"*/{record.EYES}")) for cam in eyes.glob("*/"))


def pictures(folder: Path) -> list[dict]:
    """Each picture that a camera's folder has, by its time in the trial (`t`) and its `file`."""
    return [row for row in read_jsonl(folder / INDEX) if (folder / row["file"]).is_file()]


def shown(base: Path, folder: Path) -> dict:
    """`t`: each picture's time in the trial. `files`: its address from a page in `base`."""
    rows = pictures(folder)
    place = folder.relative_to(base).as_posix()
    return {"t": [row["t"] for row in rows], "files": [quote(f"{place}/{row['file']}") for row in rows]}


def draw(run: Path) -> dict[str, int]:
    """How many pictures each robot has. They are drawn beside `drawn(run)` first, so that a stopped draw leaves nothing
    taken as whole."""
    from ..mujoco.plant import MujocoPlant
    from .replay import Replay

    run = Path(run).resolve()
    world_dir = record.world(run)
    if not (world_dir / SCENE).is_file():
        raise NoPictures(f"{run} lacks {SCENE}: the record a MuJoCo trial in a world with a render scene writes")
    case = case_of(run)
    seed = json.loads((world_dir / SCENE).read_text(encoding="utf-8"))["seed"]
    # the robot's own camera options, at the replay's rate
    updated_robots = []
    for r in case.robots:
        opts = dict(r.options or {})
        cam_o = opts.get("camera")
        if cam_o is False:
            updated_robots.append(r)
        else:
            merged_cam = {**(dict(cam_o) if isinstance(cam_o, dict) else {}), "hz": FPS}
            updated_robots.append(r.model_copy(update={"options": {**opts, "camera": merged_cam}}))
    case = case.model_copy(update={"robots": updated_robots})
    out = drawn(run)
    drawing = out.with_name(f"{out.name}.drawing")
    shutil.rmtree(drawing, ignore_errors=True)  # a draw that was stopped
    plant = MujocoPlant(render=False)  # the eyes are started here, handing nothing to a kit
    try:
        plant.build(case, seed)
        if not plant.eyes:
            raise NoPictures(f"no robot of {case.id} has a camera ({case.kit})")
        try:
            replay = Replay(plant, run)
        except ValueError as e:
            raise NoPictures(str(e)) from e
        for entity, eye in plant.eyes.items():
            eye.cfg = {**{k: v for k, v in eye.cfg.items() if k not in ("tap", "raw")}, "encoding": "jpeg"}
            eye.start(plant.world, seed, record.side(drawing, entity))
        due = 1.0 / FPS  # each eye drew the start's picture as it started
        for t in replay.times.tolist():
            if t + 1e-9 < due:
                continue
            due = t + 1.0 / FPS
            replay.at(t)
            for entity, eye in plant.eyes.items():
                try:
                    eye.draw()
                except (RuntimeError, TimeoutError) as e:
                    raise NoPictures(f"{entity}'s camera drew no picture of {t:g} s: {e}") from e
        count = {entity: eye.camera.report()["frames"] for entity, eye in plant.eyes.items()}
    finally:
        plant.close()
    shutil.rmtree(out, ignore_errors=True)
    drawing.replace(out)
    return count
