"""Each robot's own camera in a trial's page (watch.py): the pictures its first camera drew, which the page shows in
step with the trial, each as it was drawn. No video is made of them: the pictures are the record, and anyone may make
one.

Two sources, and the page says which:
- **drawn in the trial** (`eyes/<camera>/`, a match's side's in `a/eyes/<camera>/` or `b/eyes/<camera>/`: rtb/record
  and rtb/render/camera.py): what the robot's camera drew while the trial was played, where its world rendered (a
  trial with a camera, `rtb dev play --render`). In a trial with a solver these are the pictures its robot was given.
- **drawn afterwards** (`<trial>.eyes/<camera>/` beside the trial's folder, a match's side's in `<trial>.eyes/a/` or
  `b/`: `draw`, `rtb watch --eyes`): for a trial that kept none, because its robots' cameras were off or its world did
  not render. The trial's scene is built again from its `trial.json` and seed with each robot's camera on and no robot
  started; then, for each line of `world/poses.jsonl`, every recorded body and mover is put where the record has it and
  each robot's camera draws a picture, as it draws one in a trial (rtb/mujoco/eye.py). They are what a camera on that
  robot would have seen: nobody saw them in the trial. It needs what a camera needs: the GPU and the world's visual
  model. They are drawn into `<trial>.eyes.drawing/`, which becomes `<trial>.eyes/` once all are drawn, so a draw that
  is stopped leaves nothing taken as whole, and an earlier drawing stays until a new one is. The trial's folder is not
  touched.

A trial whose robot had a camera and that has neither is the usual one: a plain `rtb dev play` draws no pictures.
`undrawn` names its robots, and the page says so where the camera would be, with the command that draws it.

`shown` is what the page needs of either: each picture's time in the trial and its file, as the page beside the
trial's folder reaches it. The page shows, at each moment, the newest picture drawn by then.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote

from .. import record
from .poses import POSES, SCENE

INDEX = "index.jsonl"
FPS = 10  # of the pictures drawn afterwards


class NoPictures(ValueError):
    """A trial whose robots' camera views cannot be drawn afterwards: why."""


def drawn(run: Path) -> Path:
    """Where `draw` puts the pictures it draws of the trial in `run`: beside its folder, `<trial>.eyes/`."""
    run = Path(run).resolve()
    return run.parent / f"{run.name}.eyes"


def camera(view) -> str:
    """The name of a side's first camera (`view`, the case as that side has it), whose folder the page shows: its
    kit's sheet's first camera (rtb/kits), else the one any other body has, `front` (rtb/mujoco/robots/base.py)."""
    from ..kits import sheet_for

    sheet = sheet_for(view.robot.name, view.robot.options)
    return sheet.cameras[0].name if sheet is not None and sheet.cameras else "front"


def folder(run: Path, view) -> tuple[Path, bool] | None:
    """Where the first camera's pictures of a side (`view`) are, and whether they were drawn in the trial (else
    afterwards, `draw`); None for a robot with none."""
    name, entity = camera(view), view.robot.entity
    for found, in_run in ((record.eyes(run, entity) / name, True),
                          (record.side(drawn(run), entity) / name, False)):
        if (found / INDEX).is_file():
            return found, in_run
    return None


def undrawn(run: Path) -> list[str]:
    """The robots that had a camera in the trial, as its `trial.json` gives each and the plant decides it
    (`categories.has_camera`: a kit's own unless the case turns it off), and of whose camera there are no pictures.
    The page says so, and `rtb watch` in its note (`undrawn_note`). A robot whose camera was off is not one, though
    `draw` draws what a camera on it would have seen."""
    from ..core.categories import has_camera

    return [view.robot.entity for view in record.case_of(run).sides()
            if has_camera(view) and folder(run, view) is None]


def undrawn_note(run: Path) -> str | None:
    """What `rtb watch` says once it has written the page of a trial with `undrawn` cameras, with the command that
    draws them; None for a trial with none."""
    robots = undrawn(run)
    if not robots:
        return None
    whose = "the robot's camera is" if robots == ["robot"] else (
        f"{robots[0]}'s camera is" if len(robots) == 1 else " and ".join(f"{e}'s" for e in robots) + " cameras are")
    return (f"note: {whose} not in it: the trial kept no pictures. `rtb watch {run} --eyes` draws "
            f"{'it' if len(robots) == 1 else 'them'} afterwards from the record")


def shown(base: Path, folder: Path) -> dict:
    """The pictures in `folder` for a page in `base`: `t`, each one's time in the trial, and `files`, each one's
    address from `base`, as the page reaches it. In the order they were drawn; a line of the index whose picture is
    not there (a trial stopped as it wrote one) is left out."""
    rows = []
    for line in (folder / INDEX).read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:  # a last line the trial did not finish writing
            continue
        if (folder / str(row.get("file"))).is_file():
            rows.append(row)
    place = folder.relative_to(base).as_posix()
    return {"t": [row["t"] for row in rows], "files": [quote(f"{place}/{row['file']}") for row in rows]}


def draw(run: Path) -> dict[str, int]:
    """Draw each robot's first camera's view of the trial afterwards, from its record, into `drawn(run)` (the module's
    text): how many pictures each robot's has. `NoPictures` for a trial it cannot be done for."""
    import mujoco
    import numpy as np

    from ..core.world import WorldMap
    from ..mujoco.geoms import body_poses
    from ..mujoco.plant import MujocoPlant

    run = Path(run).resolve()
    world_dir = record.world(run)
    lacks = [str(path.relative_to(run)) for path in (world_dir / SCENE, world_dir / POSES, run / record.TRIAL)
             if not path.is_file()]
    if lacks:
        raise NoPictures(f"{run} lacks {', '.join(lacks)}: the record a MuJoCo trial in a world with a render "
                         "scene writes")
    case = record.case_of(run)
    seed = json.loads((world_dir / SCENE).read_text(encoding="utf-8"))["seed"]
    rows = []
    for line in (world_dir / POSES).read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:  # a last line the trial did not finish writing
            continue
        if "t" in row:
            rows.append(row)
    if not rows:
        raise NoPictures(f"{run}'s {POSES} has no line: the trial ended before its first tick")
    # Preserve each robot's existing camera options (fisheye, grayscale, noise_std, width/height) while setting replay hz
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
    world = WorldMap.load(case.world).for_seed(seed)
    out = drawn(run)
    drawing = out.with_name(f"{out.name}.drawing")
    shutil.rmtree(drawing, ignore_errors=True)  # a draw that was stopped
    plant = MujocoPlant(render=False)  # the eyes are started here, each drawing JPEGs and handing none to its kit
    try:
        plant.build(case, seed)
        if not plant.eyes:
            raise NoPictures(f"no robot of {case.id} has a camera ({case.kit})")
        with tempfile.TemporaryDirectory(prefix="rtb-eyes-") as scratch:
            ids = np.array(plant.record_geometry(Path(scratch) / "geometry.npz")["ids"], dtype=int)
        if len(ids) != len(rows[0]["bodies"]):
            raise NoPictures(f"{run}'s record has {len(rows[0]['bodies'])} bodies and its case builds {len(ids)}: "
                             "the code has changed since it was recorded")
        for entity, eye in plant.eyes.items():
            eye.cfg = {**{k: v for k, v in eye.cfg.items() if k not in ("tap", "raw")}, "encoding": "jpeg"}
            eye.start(world, seed, record.side(drawing, entity))
        m, d = plant.model, plant.data
        sites = [s for s in range(m.nsite) if int(m.site_bodyid[s]) in set(ids.tolist())]
        local = {s: _matrix(mujoco, m.site_quat[s]) for s in sites}
        next_t = 1.0 / FPS  # each eye drew the start's picture as it started
        for row in rows:
            if row["t"] + 1e-9 < next_t:
                continue
            next_t = row["t"] + 1.0 / FPS
            bodies = np.array(row["bodies"])
            d.xpos[ids], d.xquat[ids] = bodies[:, :3], bodies[:, 3:7]
            for b, quat in zip(ids, bodies[:, 3:7]):
                d.xmat[b] = _matrix(mujoco, quat).ravel()
            for s in sites:  # a kit's camera may sit on a site of a body (the Microduck's head camera)
                b = int(m.site_bodyid[s])
                rot = d.xmat[b].reshape(3, 3)
                d.site_xpos[s], d.site_xmat[s] = d.xpos[b] + rot @ m.site_pos[s], (rot @ local[s]).ravel()
            d.time = row["t"]
            movers = {mv.name: tuple(float(v) for v in at) for mv, at in zip(plant.movers, row["movers"])}
            asked = {}
            for entity, eye in plant.eyes.items():  # as `Eye._shown`, the bodies and movers where the record has them
                seen = body_poses(d, eye.bodies) if eye.bodies else None
                asked[entity] = eye.camera.request(row["t"], eye.pose(), movers, robot=seen,
                                                   views=eye.adapter.view_poses(), shots=row.get("shots"))
            for entity, ticket in asked.items():
                try:
                    if ticket is None:
                        raise RuntimeError(f"it took no request: {plant.eyes[entity].camera.error}")
                    ticket.picture(60.0)
                except (RuntimeError, TimeoutError) as e:
                    raise NoPictures(f"{entity}'s camera drew no picture of {row['t']:g} s: {e}") from e
        count = {entity: eye.camera.report()["frames"] for entity, eye in plant.eyes.items()}
    finally:
        plant.close()
    shutil.rmtree(out, ignore_errors=True)
    drawing.replace(out)
    return count


def _matrix(mujoco, quat):
    import numpy as np

    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat, dtype=float) / np.linalg.norm(quat))
    return out.reshape(3, 3)
